"""Offline pool admission, crash recovery and immutable Hub publication."""
from contextlib import closing
from dataclasses import replace
import json
import os
from types import SimpleNamespace

import pytest

from prismaquant import campaign_disk_governor as disk, pact_checkpoint_catalog as catalog
from prismaquant.campaign_disk_governor import (
    CampaignDiskGovernor, CampaignLifecycleController, pool_pressure_state, probe_pool_storage, verify_writer_mount_durability,
)
from prismaquant.dag_federated_contracts import PoolStorageSnapshot
from prismaquant.dag_protocol import DiskUsage, JobState, JobStatus, ResourceReq, SubmissionRecord
from prismaquant.dag_reconciler import CampaignStatus, ControllerLedger, Reconciler, filesystem_usage
from prismaquant.digests import bytes_sha256hex
from prismaquant.federated_release_contracts import (
    CampaignLifecycleState as State, CampaignPublicationReceipt, PruneCandidateFile, PublishedFileEntry,
    PublisherIdentityConfig, RevisionPublicationReceipt, ShipcardFederatedEvidenceSlot,
    VolunteerPoolAttribution, validate_model_card_pool_attribution,
)
from tools import publish_artifact as publish

TIB = 1 << 40
POOL = PoolStorageSnapshot(
    pool_name="storage_pool", pool_total_bytes=424 * TIB // 10, pool_used_bytes=306 * TIB // 10,
    ops_reserve_bytes=2 * TIB, dataset_quota_bytes=8 * TIB, dataset_used_bytes=0,
    fs_total_bytes=16 * TIB, fs_used_bytes=6 * TIB, outstanding_unmaterialized_claims_bytes=0,
)
DEMAND = dict(base_weight_bytes=100, rolling_gram_bytes=50, cold_expert_gram_bytes=20,
              candidate_pool_bytes=70, trusted_pool_bytes=30, export_bytes=100, scratch_bytes=10,
              retry_bytes=12, zfs_overhead_bytes=7)
DATASET = "storage_pool/campaigns"
SNAPSHOT = DATASET + "@pilot"
TEAM = PublisherIdentityConfig("team", "Alex Leader", "Community", "https://example.org/team")
SLOT = ShipcardFederatedEvidenceSlot(1, "pilot", "A", "1" * 64, 3, "2" * 64, "3" * 64, 901,
                                    "https://example.org/archive/v1", "4" * 64, {"sm_121": 3}, "team", 2)


@pytest.fixture
def ledger(tmp_path):
    with closing(ControllerLedger(tmp_path / "ledger" / "ledger.db")) as ledger:
        yield ledger


def _governor(ledger, root=None):
    root = root or ledger.path.parent.parent
    return CampaignDiskGovernor(ledger, root, expected_source_dataset=DATASET,
                                findmnt_probe=lambda _: (str(root), DATASET))


def _control(ledger, root, **kwargs):
    return CampaignLifecycleController(ledger, "pilot", root, expected_source_dataset=DATASET,
                                       findmnt_probe=lambda _: (str(root), DATASET), **kwargs)


def _exists(name):
    return name == SNAPSHOT


@pytest.mark.parametrize("used,state", [(7499, "ADMIT"), (7500, "PAUSE"), (7501, "PAUSE"),
                                        (8499, "PAUSE"), (8500, "STOP"), (8501, "STOP")])
def test_pressure_and_admission(ledger, used, state):
    assert pool_pressure_state(used, 10000) == state
    governor = _governor(ledger)
    sample = replace(POOL, pool_used_bytes=used, pool_total_bytes=10000, ops_reserve_bytes=0)
    with pytest.raises(ValueError, match="available" if state == "ADMIT" else state):
        governor.reserve("over", sample, **DEMAND)
    assert governor.outstanding_bytes(POOL.pool_name) == 0
    if state == "ADMIT":
        assert governor.reserve("fits", replace(sample, pool_used_bytes=7101), **DEMAND) == 399


def test_reconciler_and_governor_share_active_envelopes(ledger, tmp_path):
    fs = filesystem_usage(str(tmp_path)).device_id
    running = JobStatus(JobState.RUNNING)
    outside = SubmissionRecord("a" * 64, "outside")
    ledger.record(outside, running, {fs: 40})
    assert ledger.reserved(fs) == 40
    governor = _governor(ledger)
    assert governor.admissible_bytes(replace(POOL, dataset_quota_bytes=439)) == 399
    governor.reserve("pilot", POOL, **DEMAND)
    assert ledger.reserved(fs) == ledger.reserved(POOL.pool_name) == 439
    usage = DiskUsage(device_id=fs, used_bytes=440, total_bytes=1000)
    reconciler = Reconciler(None, None, ledger, tmp_path, usage=lambda _: usage)
    request = ResourceReq(filesystem=str(tmp_path), output_bytes=2)
    status = CampaignStatus()
    assert reconciler._claims(request, status, "outside") is None
    assert "available 1" in status.waiting["outside"]
    reconciler.campaign_id = "pilot"
    claims = reconciler._claims(request, status, "inside")
    assert claims == {fs: 2}
    inside = SubmissionRecord("b" * 64, "inside")
    ledger.record(inside, running, claims, campaign_id="pilot")
    assert ledger.reserved(fs) == 439
    overflow = replace(request, output_bytes=399)
    assert reconciler._claims(overflow, status, "more") is None
    ledger.record(inside, running, {fs: 401}, campaign_id="pilot")
    assert governor.outstanding_bytes(POOL.pool_name) == 441
    ledger.record(inside, JobStatus(JobState.SUCCEEDED), {})
    assert ledger.reserved(fs) == 439
    governor.release(POOL.pool_name, "pilot")
    assert ledger.reserved(fs) == 40


def test_aliases_share_one_dataset_key(ledger, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    a, b = _governor(ledger, first), _governor(ledger, second)
    a.reserve("a", POOL, base_weight_path=first / "w", **DEMAND)
    assert b.refcount(second / "w") == 1
    b.reserve("b", POOL, base_weight_path=second / "w", **DEMAND)
    assert a.refcount(first / "w") == 2
    assert b.outstanding_bytes(POOL.pool_name) == 698


@pytest.mark.parametrize("bad", ["-bad", "pool/../data", "pool//data", "pool/data..bak", "p;cmd", "pool/shared",
                                 "storage_pool/shared", "pool/shared/a", "/mnt/shared", None])
def test_validate_names_before_probing(bad):
    with pytest.raises(ValueError):
        verify_writer_mount_durability("/mnt/campaigns", output_bytes=1, expected_source_dataset=bad,
                                       sync_probe=pytest.fail, findmnt_probe=pytest.fail)
    with pytest.raises(ValueError):
        probe_pool_storage(bad, used_available_probe=pytest.fail)


@pytest.mark.parametrize("quota,sync", [("8", "standard"), ("0", "standard"), ("none", "standard"), ("8", "disabled")])
def test_real_probe_protocol_without_storage_access(monkeypatch, quota, sync):
    outputs = {
        ("zfs", "get", "-Hp", "-o", "property,value", "used,available,quota,sync", DATASET):
            f"used\t4\navailable\t2\nquota\t{quota}\nsync\t{sync}\n",
        ("findmnt", "-J", "-T", "/mnt/campaigns"):
            json.dumps(dict(filesystems=[dict(target="/mnt/campaigns", source=DATASET, fstype="zfs", options="rw")])),
        ("zfs", "list", "-H", "-t", "snapshot", "-o", "name", SNAPSHOT): SNAPSHOT + "\n",
    }

    def run(argv, **kwargs):
        assert kwargs == dict(shell=False, check=True, capture_output=True, text=True)
        return SimpleNamespace(stdout=outputs.pop(tuple(argv)))

    monkeypatch.setattr(disk.subprocess, "run", run)
    if (quota, sync) == ("8", "standard"):
        assert disk.default_zfs_storage_probe(DATASET) == dict(used=4, available=2, quota=8, sync=sync)
    else:
        with pytest.raises(ValueError):
            disk.default_zfs_storage_probe(DATASET)
    assert disk.default_findmnt_probe("/mnt/campaigns") == ("/mnt/campaigns", DATASET, "zfs", "rw")
    assert disk.default_zfs_snapshot_exists(SNAPSHOT)
    assert not outputs


def test_pool_and_ledger_charge_each_byte_once(ledger):
    governor = _governor(ledger)
    limits = {key: value for key, value in vars(POOL).items()
              if not key.startswith(("pool_", "outstanding_"))}
    sample = probe_pool_storage("storage_pool", used_available_probe=lambda name: (
        POOL.pool_used_bytes, POOL.pool_total_bytes - POOL.pool_used_bytes), **limits)
    assert sample == POOL
    assert governor.admissible_bytes(POOL) == 5_180_898_790_080
    ledger.db.execute("INSERT INTO claims VALUES ('node',1,?,40)", (governor.fs_key,))
    assert governor.reserve("a", lambda: POOL, **DEMAND) == 399
    net = replace(POOL, outstanding_unmaterialized_claims_bytes=439)
    assert governor.admissible_bytes(net) == governor.admissible_bytes(POOL) == 5_180_898_789_641
    with pytest.raises(ValueError, match="exactly once"):
        governor.admissible_bytes(net, reconciler_subtraction_bytes=439)
    with pytest.raises(ValueError, match="exactly once"):
        governor.admissible_bytes(replace(POOL, outstanding_unmaterialized_claims_bytes=40))
    assert governor.outstanding_bytes("other") == 0
    governor.set_materialized(POOL.pool_name, "a", 200)
    assert governor.outstanding_bytes(POOL.pool_name) == 239
    assert governor.admissible_bytes(replace(POOL, pool_used_bytes=POOL.pool_used_bytes + 200)) == 5_180_898_789_641


def test_overlapping_campaigns_share_one_reservation_and_rollback(ledger, tmp_path):
    a, b = _governor(ledger), _governor(ledger)
    base, side = tmp_path / "base", tmp_path / "side"
    demand = dict(DEMAND, base_weight_path=base, sidecars={side: 11})
    pool = replace(POOL, dataset_quota_bytes=709)
    assert a.reserve("a", pool, **demand) == a.reserve("a", pool, **demand) == 410
    b.reserve("b", pool, **demand)
    assert b.admissible_bytes(pool) == 0
    assert a.refcount(base) == b.refcount(side) == 2
    with pytest.raises(ValueError, match="available"):
        a.reserve("over", pool, **demand)
    assert b.refcount(side) == 2
    with pytest.raises(ValueError, match="identity"):
        a.reserve("different", pool, **dict(demand, base_weight_bytes=99))
    a.set_materialized(pool.pool_name, "a", 100, path=base)
    a.release(pool.pool_name, "a")
    assert b.refcount(base) == b.refcount(side) == 1
    assert b.outstanding_bytes(pool.pool_name) == 310
    b.release(pool.pool_name, "b")
    assert a.outstanding_bytes(pool.pool_name) == a.refcount(side) == 0


@pytest.mark.parametrize("fault", [None, "disabled", "mount", "device", "dataset", "empty"])
def test_writer_probes(fault):
    target, dataset = "/mnt/campaigns", "tank/campaigns"

    def probe():
        return verify_writer_mount_durability(
            target, output_bytes=0 if fault == "empty" else 7, expected_source_dataset=dataset,
            sync_probe=lambda name: "disabled" if fault == "disabled" else "standard",
            findmnt_probe=lambda path: ("/mnt" if fault == "mount" else target,
                                        "tank/other" if fault == "dataset" else dataset),
            stat_probe=lambda path: SimpleNamespace(st_dev=2 if path == target and fault != "device" else 1),
        )

    if fault:
        with pytest.raises(ValueError):
            probe()
    else:
        assert probe().mounted_source_dataset == dataset


def _hub(*, stale=False):
    def repo_info(*, repo_id, repo_type, revision, files_metadata):
        row = next(r for r in _receipt().revisions if revision in (r.revision, r.result_commit))
        assert repo_id == row.repo_id and repo_type == "model"
        return SimpleNamespace(sha="0" * 40 if stale and not files_metadata else row.result_commit, siblings=[
            SimpleNamespace(rfilename=f.path, size=f.byte_size, lfs=dict(sha256=f.sha256))
            for f in row.file_inventory])
    return SimpleNamespace(repo_info=repo_info)


def _advance(controller, stop=State.REMOTE_VERIFIED):
    for state in State:
        if state == State.PUBLISHED:
            assert controller.publish(_receipt(), PLAN) == _receipt()
        elif state == State.REMOTE_VERIFIED:
            assert controller.verify_remote(_hub()) == state
        else:
            assert controller.transition(state) == state
        if state == stop:
            break


def test_only_persisted_verified_publication_can_prune(ledger, tmp_path):
    control = _control(ledger, tmp_path)
    _advance(control, State.RELEASE_VERIFIED)
    with pytest.raises(ValueError):
        control.transition(State.PUBLISHED)
    with pytest.raises(ValueError, match="receipt"):
        control.publish(None, PLAN)
    with pytest.raises(ValueError, match="sealed"):
        control.reconcile_publication(published=True, receipt=_receipt(), expected_revisions=PLAN[:-1])
    with pytest.raises(ValueError, match="sealed"):
        control.reconcile_publication(published=True, receipt=replace(_receipt(), revisions=_receipt().revisions[:-1]))
    control.reconcile_publication(published=True, receipt=_receipt())
    control = _control(ledger, tmp_path)
    with pytest.raises(ValueError):
        control.transition(State.REMOTE_VERIFIED)
    with pytest.raises(ValueError, match="branch head"):
        control.verify_remote(_hub(stale=True))
    assert control.state == State.PUBLISHED
    with pytest.raises(ValueError, match="remote verification"):
        control.plan_and_execute_prune(snapshot=pytest.fail, grace_snapshot_name=SNAPSHOT)
    assert control.manifest is None
    control.verify_remote(_hub())
    raw, plan, digest = ledger.db.execute("SELECT receipt,expected_revisions,verified_sha256 FROM campaign_disk").fetchone()
    assert publish.parse_published_artifact_receipt(raw) == _receipt() and len(digest) == 64
    assert set(map(tuple, json.loads(plan))) == set(PLAN)
    ledger.db.execute("UPDATE campaign_disk SET receipt=?", (raw.replace("11111111", "22222222"),))
    with pytest.raises(ValueError, match="evidence"):
        control.plan_and_execute_prune(snapshot=pytest.fail, grace_snapshot_name=SNAPSHOT)
    ledger.db.execute("UPDATE campaign_disk SET receipt=?,expected_revisions='[]'", (raw,))
    with pytest.raises(ValueError, match="sealed"):
        control.plan_and_execute_prune(snapshot=pytest.fail, grace_snapshot_name=SNAPSHOT)


def test_remote_check_cannot_commit_evidence_for_replaced_receipt(ledger, tmp_path):
    control = _control(ledger, tmp_path)
    _advance(control, State.PUBLISHED)
    hub = _hub()

    def replace_during_read(**kwargs):
        if kwargs["revision"] == "main":
            ledger.db.execute("UPDATE campaign_disk SET receipt=NULL")
        return hub.repo_info(**kwargs)

    with pytest.raises(ValueError, match="changed during remote"):
        control.verify_remote(SimpleNamespace(repo_info=replace_during_read))
    assert control.state == State.PUBLISHED
    assert ledger.db.execute("SELECT verified_sha256 FROM campaign_disk").fetchone() == (None,)


@pytest.mark.parametrize("source", ["storage_pool/other", "storage_pool/shared", "foo/shared"])
def test_campaign_refuses_wrong_mount(ledger, tmp_path, source):
    with pytest.raises(ValueError, match="dataset"):
        CampaignLifecycleController(ledger, "pilot", tmp_path, expected_source_dataset=DATASET,
                                    findmnt_probe=lambda _: (str(tmp_path), source))


@pytest.mark.parametrize("root", ["/", "/storage_pool/shared", "/mnt/shared"])
def test_campaign_refuses_protected_root_before_probe(ledger, root):
    with pytest.raises(ValueError):
        CampaignLifecycleController(ledger, "pilot", root, expected_source_dataset=DATASET, findmnt_probe=pytest.fail)


def test_snapshot_must_exist_on_the_campaign_dataset(ledger, tmp_path):
    control = _control(ledger, tmp_path)
    _advance(control)
    path = tmp_path / "keep"
    path.write_bytes(b"keep")
    for wrong in ("other/campaigns@pilot", "storage_pool/shared@pilot", DATASET + "@../pilot"):
        with pytest.raises(ValueError):
            control.plan_and_execute_prune([_candidate(path.name)], snapshot=pytest.fail, grace_snapshot_name=wrong)
    assert control.state == State.REMOTE_VERIFIED
    with pytest.raises(ValueError, match="missing"):
        control.plan_and_execute_prune([_candidate(path.name)], snapshot=lambda *_: None,
                                       snapshot_exists=lambda _: False, grace_snapshot_name=SNAPSHOT)
    assert control.state == State.PRUNE_PENDING and path.read_bytes() == b"keep"
    ledger.db.execute("UPDATE campaign_disk SET verified_sha256=NULL")
    with pytest.raises(ValueError, match="evidence"):
        control.plan_and_execute_prune(snapshot=pytest.fail, snapshot_exists=_exists)
    assert path.exists()


def _candidate(path, **changes):
    return replace(PruneCandidateFile(path, "pilot", True, 0, False), **changes)


def test_stale_pause_audit_and_resume(ledger, tmp_path):
    now = [0]
    control = _control(ledger, tmp_path, clock=lambda: now[0])
    _advance(control, State.ACCEPTED)
    result = tmp_path / "accepted"
    result.write_bytes(b"accepted")
    now[0] = 72 * 3600 - 1
    assert control.pause_if_stale() == State.ACCEPTED
    now[0] += 1
    assert control.pause_if_stale() == State.PAUSED_STALE
    with pytest.raises(ValueError):
        control.plan_and_execute_prune([_candidate(result.name)], snapshot=pytest.fail, grace_snapshot_name=SNAPSHOT)
    assert result.read_bytes() == b"accepted"
    assert control.resume() == State.ACCEPTED
    control.transition(State.SEALED)
    control.transition(State.RELEASE_VERIFIED)
    assert control.transition(publish_outcome_unknown=True) == State.HOLD_OPERATOR_AUDIT
    restarted = _control(ledger, tmp_path)
    with pytest.raises(ValueError):
        restarted.transition(State.PUBLISHED)
    assert restarted.reconcile_publication(published=False) == State.RELEASE_VERIFIED
    restarted.transition(publish_outcome_unknown=True)
    with pytest.raises(ValueError):
        restarted.reconcile_publication(published=True)
    assert restarted.reconcile_publication(published=True, receipt=_receipt(), expected_revisions=PLAN) == State.PUBLISHED
    restarted.verify_remote(_hub())
    with pytest.raises(ValueError):
        restarted.transition(State.PRUNE_PENDING)


def test_lost_publish_acknowledgement_blocks_a_second_commit(ledger, tmp_path):
    control = _control(ledger, tmp_path)
    _advance(control, State.RELEASE_VERIFIED)

    def lost():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        control.publish(lost, PLAN)
    control = _control(ledger, tmp_path)
    assert control.state == State.HOLD_OPERATOR_AUDIT
    with pytest.raises(ValueError, match="not ready"):
        control.publish(pytest.fail, PLAN)
    control.reconcile_publication(published=False)
    assert control.publish(_receipt, PLAN) == _receipt()
    assert control.state == State.PUBLISHED


def test_durable_prune_reopens_ledger_and_replays_only_saved_manifest(tmp_path, monkeypatch):
    root = tmp_path / "campaign"
    root.mkdir()
    paths = ["a", "b", "keep", "base", "archive", "foreign", "shared"]
    for path in paths:
        (root / path).write_text(path)
    calls = []

    def snapshot(name, days):
        calls.append((name, days))
        assert control.state == State.PRUNE_PENDING
        assert control.manifest.paths == ("a", "b")
        assert (root / "a").exists()

    def crash(name, *, dir_fd):
        assert calls == [(SNAPSHOT, 7)]
        if name == "b":
            raise OSError("power loss")
        unlink(name, dir_fd=dir_fd)

    candidates = [_candidate("a"), _candidate("b"), _candidate("base"),
                  _candidate("keep", created_or_downloaded_by_campaign=False),
                  _candidate("archive", is_receipt_archive=True), _candidate("foreign", owner_campaign_id="other"),
                  _candidate("shared", cross_campaign_refcount=1)]
    with closing(ControllerLedger(tmp_path / "db")) as db:
        control = _control(db, root)
        _advance(control)
        for campaign in ("pilot", "other"):
            control.governor.reserve(campaign, POOL, base_weight_path=root / "base", **DEMAND)
        unlink = os.unlink
        with monkeypatch.context() as patch:
            patch.setattr(os, "unlink", crash)
            with pytest.raises(OSError, match="power loss"):
                control.plan_and_execute_prune(candidates, snapshot=snapshot, grace_snapshot_name=SNAPSHOT,
                                               snapshot_exists=_exists)
        assert not (root / "a").exists() and (root / "b").exists()

    def remounted(info):
        return SimpleNamespace(st_dev=info.st_dev + 1, st_ino=info.st_ino, st_mode=info.st_mode,
                               st_size=info.st_size, st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns)

    monkeypatch.setattr(disk, "os", SimpleNamespace(**(vars(os) | dict(
        fstat=lambda fd: remounted(os.fstat(fd)), stat=lambda *a, **kw: remounted(os.stat(*a, **kw))))))
    with closing(ControllerLedger(tmp_path / "db")) as db:
        control = _control(db, root)
        assert control.state == State.PRUNE_PENDING
        with pytest.raises(ValueError, match="missing"):
            control.plan_and_execute_prune(snapshot=pytest.fail, snapshot_exists=lambda _: False)
        assert (root / "b").exists()
        plan = control.plan_and_execute_prune([_candidate("keep")], snapshot=pytest.fail, snapshot_exists=_exists)
        assert plan.paths == ("a", "b")
        assert control.state == State.PRUNED
        assert control.plan_and_execute_prune(snapshot=pytest.fail) == plan
        assert control.governor.refcount(root / "base") == 1
    assert sorted(p.name for p in root.iterdir()) == sorted(paths[2:])


@pytest.mark.parametrize("path", ["../outside", "/absolute", "link", "alias/outside"])
def test_prune_refuses_unsafe_path_before_snapshot(ledger, tmp_path, path):
    root = tmp_path / "campaign"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("keep")
    (root / "link").symlink_to(outside)
    (root / "alias").symlink_to(tmp_path)
    control = _control(ledger, root)
    _advance(control)
    with pytest.raises((ValueError, OSError)):
        control.plan_and_execute_prune([_candidate(path)], grace_snapshot_name=SNAPSHOT, snapshot=pytest.fail)
    assert control.state == State.REMOTE_VERIFIED and outside.read_text() == "keep"


def test_snapshot_failure_and_replacement_preserve_file(ledger, tmp_path):
    control = _control(ledger, tmp_path)
    _advance(control)
    path = tmp_path / "payload"
    path.write_text("ok")
    with pytest.raises(ValueError, match="snapshot failed"):
        control.plan_and_execute_prune([_candidate("payload")], snapshot=lambda *_: False,
                                       grace_snapshot_name=SNAPSHOT)
    assert control.state == State.PRUNE_PENDING and path.read_text() == "ok"
    path.write_text("new file")
    with pytest.raises(ValueError, match="changed"):
        control.plan_and_execute_prune(snapshot=lambda *_: True, snapshot_exists=_exists)
    assert path.read_text() == "new file"


def test_new_reference_during_snapshot_blocks_unlink(ledger, tmp_path):
    control = _control(ledger, tmp_path)
    _advance(control)
    path = tmp_path / "weights"
    path.write_bytes(b"w" * 100)

    def snapshot(name, days):
        control.governor.reserve("other", POOL, base_weight_path=path, **DEMAND)

    with pytest.raises(ValueError, match="cross-campaign"):
        control.plan_and_execute_prune([_candidate(path.name)], snapshot=snapshot, grace_snapshot_name=SNAPSHOT,
                                       snapshot_exists=_exists)
    assert path.exists() and control.state == State.PRUNE_PENDING
    control.governor.release(POOL.pool_name, "other")
    control.plan_and_execute_prune(snapshot=pytest.fail, snapshot_exists=_exists)
    assert not path.exists()


def _catalog(namespace, **extra):
    file = dict(bytes=4, sha256="a" * 64)
    empty = dict(shards=[], resident_bytes=0, params=0)
    table = catalog.codec.encoded(dict(
        schema=catalog.SENSITIVITY_SCHEMA, formats=["PQ_BF16_R1024"], mixed_formats={}, fixed_formats={},
        choice_width=1, shards={"w": file}, assets={"tokenizer_config.json": file, "tokenizer.json": file},
        blocks={"0": [[0, 0, 4, 4, 5]]}, loss_scale=1, quantizable_params=1, total_unique_params=1,
        components=dict(base=empty | dict(params=1), ple=empty, vision=empty, mtp=empty | dict(refusal=None)),
        frontiers={edition: [[4, 5, "AA=="]] for edition in catalog.EDITIONS}))
    index = catalog.codec.encoded(dict(
        schema=catalog.INDEX_SCHEMA, sensitivity_sha256=bytes_sha256hex(table),
        serving_sha256="b" * 64, optional_residency_sha256=catalog.codec.sha256({}),
        text_only_engine_args=[], common_engine_args=[], tiers={}, repo_id=f"{namespace}/model",
        weight_content_schema="prismaquant.weight_content_manifest/1", flagship="small", base_model="base/model",
        serving_image="registry.example.org/pq@sha256:" + "b" * 64, **extra))
    return catalog.CheckpointCatalog(index, table)


CHOICE = SimpleNamespace(shards=["w"], formats=["PQ_BF16_R1024"], resident_bytes=4, vision=False, mtp=False,
                         edition="a16", budget_bytes=5, kv_reserve_bytes=0, loss_ticks=5, wire_bytes=4,
                         required_engine_args=[])


def _card(slot, **build):
    model_sha = "f" * 64
    record = dict(slot="federated_provenance", model_sha=model_sha, passed=True, metrics=slot.to_dict())
    return dict(schema="prismaquant.shipcard/1", created="now", model_dir="model", model_sha=model_sha,
                reserved_file_bytes=262144, artifact_bytes=1, slots={"federated_provenance": record},
                build=dict(total_unit_count=5, trusted_pool_manifest_sha256=slot.trusted_pool_manifest_sha256, **build))


def test_total_count_and_publisher_must_be_explicit():
    with pytest.raises(ValueError, match="total_unit_count"):
        catalog.pool_attribution(evidence=SLOT)
    with pytest.raises(ValueError, match="publisher"):
        catalog.campaign_publisher({})


def test_default_publisher_keeps_verbatim_template(tmp_path):
    with pytest.raises(ValueError, match="repo_id"):
        _catalog("team")
    default = _catalog("rdtand")
    metadata = default.revision_metadata("main", CHOICE)
    assert metadata["LICENSE"] == publish._LICENSE_TEMPLATE.read_bytes().replace(b"<repository>", b"model")
    for path, data in metadata.items():
        (tmp_path / path).write_bytes(data)
    assert publish._publication_license_problem(tmp_path, "rdtand/model", publisher=default.publisher) is None
    assert publish._publication_license_problem(tmp_path, "team/model", publisher=TEAM)


def test_campaign_cli_rejects_override_before_stamping_or_upload(tmp_path, capsys):
    from prismaquant.shipcard import open_shipcard

    model = _catalog("team", campaign_publisher=vars(TEAM))
    metadata = model.revision_metadata("main", CHOICE)
    root = tmp_path / "model"
    root.mkdir()
    for name in ("README.md", "LICENSE"):
        (root / name).write_bytes(metadata[name])
    (root / "config.json").write_text('{"model_type":"qwen3"}')
    (root / "model.safetensors").write_bytes(b"weights")
    open_shipcard(root, build={"achieved_bpp": {"value": 4.75}})
    before = (root / "shipcard.json").read_bytes()
    config = tmp_path / "publisher.json"
    config.write_text(json.dumps(vars(TEAM)))
    assert publish.main([str(root), "--repo-id", "team/model", "--publisher-config", str(config),
                         "--campaign-id", "pilot", "--dry-run", "--force-unverified", "--confirm-name", "model"]) == 2
    assert "without overrides" in capsys.readouterr().err
    assert (root / "shipcard.json").read_bytes() == before
    assert publish.main([str(root), "--repo-id", "team/model", "--publisher-config", str(config),
                         "--campaign-id", "pilot", "--dry-run"]) == 2
    assert "federated attribution" in capsys.readouterr().err


@pytest.mark.parametrize("from_slot", [False, True])
def test_model_card_and_publisher_agree_on_the_sealed_summary(tmp_path, from_slot):
    expected = VolunteerPoolAttribution.from_shipcard_slot(SLOT, total_unit_count=5)
    fields = (dict(federated_provenance=SLOT.to_dict(), total_unit_count=5) if from_slot else
              dict(volunteer_pool_attribution=dict(vars(expected), participating_hardware_classes={"sm_121": 3})))
    model = _catalog("team", campaign_publisher=vars(TEAM), **fields)
    card = _card(SLOT)
    assert catalog.shipcard_pool_attribution(card, model.attribution) == expected
    with pytest.raises(ValueError, match="differs"):
        catalog.shipcard_pool_attribution(card, replace(expected, verified_unit_count=3, total_unit_count=6))
    for name in ("small", "main"):
        for path, data in model.revision_metadata(name, CHOICE).items():
            (tmp_path / path).write_bytes(data)
        license_text = (tmp_path / "LICENSE").read_text()
        assert "Robert Tand" not in license_text and "rdtand" not in license_text
        assert "Alex Leader" in license_text and "https://huggingface.co/team/model" in license_text
        readme = tmp_path / "README.md"
        validate_model_card_pool_attribution(readme.read_text(), expected)
        policy = dict(publisher=TEAM, attribution=expected)
        assert publish._publication_license_problem(tmp_path, "team/model", **policy) is None
        readme.write_text(readme.read_text().replace("3 of 5", "4 of 5"))
        assert "attribution" in publish._publication_license_problem(tmp_path, "team/model", **policy)


def _pins(files):
    return {name: dict(bytes=len(raw), sha256=bytes_sha256hex(raw)) for name, raw in files.items()}


@pytest.mark.parametrize("fault", [None, "swap", "missing weight", "catalog shard", "metadata",
                                   "revision", "files_sha256", "reuse", "spec", "weight map"])
def test_federated_package_checks_every_native_revision(tmp_path, fault):
    import numpy as np
    from safetensors.numpy import save
    from prismaquant.pact_checkpoint_reuse import revision_reuse

    model = _catalog("team", campaign_publisher=vars(TEAM), federated_provenance=SLOT.to_dict(), total_unit_count=5)
    codec = catalog.codec
    assets = {"tokenizer.json": b'{"model":{}}', "tokenizer_config.json": b'{"vocab_size":4}'}
    sizes = {"small": 4, "large": 8}
    weights = {f"{name}.safetensors": save({"proj.weight": np.arange(size, dtype=np.uint8)})
               for name, size in sizes.items()}
    shards = {f"{name}.safetensors": dict(tensors=["proj.weight"], payload_bytes=size, modules={})
              for name, size in sizes.items()}
    config = dict(architectures=["ExampleForCausalLM"])
    serving = codec.encoded(dict(schema=f"{catalog.SCHEMA}.serving.v1", config=config, shards=shards,
                                 config_sha256=codec.sha256(config), optional_residency={},
                                 manifest=dict(pricing_backend="cuda")))
    table = codec.encoded(dict(model.table, formats=["PQ_BF16_R1024", "PQ_FP8_R1024"],
                               shards=_pins(weights), assets=_pins(assets),
                               blocks={"0": [[0, 0, 8, 8, 2], [1, 1, 4, 4, 5]]},
                               frontiers={edition: ([[4, 5, catalog.encode_choices([1], 1)]] if edition != "a16" else [])
                                          + [[8, 2, "AA=="]] for edition in catalog.EDITIONS}))
    tiers = {name: dict(vision=False, mtp=False, required_engine_args=[], native_revision=name, edition="blackwell",
                        resident_bytes=size, budget_bytes=size, loss_ticks=5 if size == 4 else 2)
             for name, size in sizes.items()}
    spec = tmp_path / "spec.json"
    spec_tiers = {name: dict(tier, files=_pins(assets | {f"{name}.safetensors": weights[f"{name}.safetensors"]}))
                  for name, tier in tiers.items()}
    if fault == "spec":
        spec_tiers["large"]["files"] = spec_tiers["small"]["files"]
    spec.write_bytes(codec.encoded(dict(flagship="small", repo_id="team/model", tiers=spec_tiers)))
    index = codec.encoded(dict(model.index, tiers=tiers, catalog_revision="catalog",
                               sensitivity_sha256=bytes_sha256hex(table), package_sha256=bytes_sha256hex(spec.read_bytes()),
                               serving_sha256=bytes_sha256hex(serving)))
    model = catalog.CheckpointCatalog(index, table)
    common = {catalog.INDEX: index, catalog.SENSITIVITY: table}
    trees = {"catalog": {**common, catalog.SERVING: serving, **assets, **weights}}
    for name in ("small", "large", "main"):
        tier = "small" if name == "main" else name
        choice = model.select(sizes[tier], "blackwell")
        shard = f"{tier}.safetensors"
        mapping = {"proj.weight": "foreign" if name == "large" and fault == "weight map" else shard}
        files = trees[name] = {**model.revision_metadata(name, choice), **assets, shard: weights[shard],
                               catalog.CONFIG: codec.encoded(config), catalog.WEIGHT_INDEX: codec.encoded(dict(weight_map=mapping))}
        if name == "main":
            files.update(common)
        if name == "large" and fault == "metadata":
            files["README.md"] += b"extra"
        if name == "small" and fault == "missing weight":
            del files[shard]
        build = dict(revision=name, files_sha256=codec.sha256(_pins(files)))
        if name == "large" and fault in build:
            build[fault] = "0" * 64
        files[catalog.SHIPCARD] = codec.encoded(_card(SLOT, **build))
    if fault == "swap":
        trees["small"], trees["large"] = trees["large"], trees["small"]
    if fault == "catalog shard":
        del trees["catalog"]["large.safetensors"]
    output = tmp_path / "package"
    for name, files in trees.items():
        for path, data in files.items():
            target = output / name / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    revisions = {name: _pins(files) for name, files in trees.items()}
    reuse = revision_reuse(revisions, shards, {})
    if fault == "reuse":
        reuse["catalog_unique_packaged_bytes"] += 1
    (output / catalog.UPLOAD_PLAN).write_bytes(codec.encoded(dict(
        schema=f"{catalog.SCHEMA}.upload.v1", revisions=revisions, reuse=reuse)))
    from prismaquant import federated_catalog_verify

    if fault:
        with pytest.raises(ValueError):
            federated_catalog_verify.verify_federated_revision_trees(output, spec=spec, publisher=TEAM)
    else:
        assert federated_catalog_verify.verify_federated_revision_trees(output, spec=spec, publisher=TEAM) == revisions


PLAN = tuple(("team/model", name) for name in ("small", "large", "main", "catalog"))


def _receipt():
    def revision(i, name):
        card = PublishedFileEntry("shipcard.json", 4, bytes_sha256hex(b"card"))
        weights = PublishedFileEntry("model.safetensors", 6, bytes_sha256hex(b"weight"))
        index = PublishedFileEntry("manifests/index.json", 2, bytes_sha256hex(b"{}"))
        files = (index,) if name == "catalog" else (weights, card)
        return RevisionPublicationReceipt("team/model", name, "0" * 40, str(i) * 40, files,
                                          "PASS", None if name == "catalog" else card.sha256)
    return CampaignPublicationReceipt("pilot", "team", tuple(
        revision(i, name) for i, (_, name) in enumerate(PLAN, 1)))


@pytest.mark.parametrize("fault", [None, "commit", "branch", "extra", "missing", "size", "lfs_size", "lfs", "hash", "short",
                                   "digest", "omitted", "override"])
def test_remote_audit_at_immutable_commits(fault):
    receipt = _receipt()
    by_commit = {r.result_commit: r for r in receipt.revisions}
    observed, streamed = [], []

    def repo_info(*, repo_id, repo_type, revision, files_metadata):
        assert repo_id == "team/model" and repo_type == "model"
        observed.append(revision)
        if not files_metadata:
            commit = next(r.result_commit for r in receipt.revisions if r.revision == revision)
            return SimpleNamespace(sha="0" * 40 if fault == "branch" and revision == "main" else commit)
        rows = [SimpleNamespace(rfilename=f.path, size=f.byte_size,
                                lfs={"sha256": f.sha256} if f.path.endswith(".safetensors") else None)
                for f in by_commit[revision].file_inventory]
        if revision == "2" * 40:
            if fault == "extra":
                rows.append(SimpleNamespace(rfilename="extra", size=7))
            if fault == "missing":
                rows.pop()
            if fault == "size":
                rows[0].size += 1
            if fault == "lfs_size":
                rows[0].lfs["size"] = 1234
            if fault == "lfs":
                rows[0].lfs["sha256"] = "e" * 64
            if fault == "digest":
                rows[0].lfs["sha256"] = ""
        return SimpleNamespace(sha="main" if fault == "commit" else revision, siblings=rows)

    def fetch(repo, commit, path):
        assert repo == "team/model" and commit in by_commit
        streamed.append((commit, path))
        if path == "shipcard.json":
            return [b"ca", b"rd"]
        assert path == "manifests/index.json"
        return [b"[]" if fault == "hash" else b"{" if fault == "short" else b"{}"]

    def verify():
        publish.verify_published_revisions_remote(
            SimpleNamespace(repo_info=repo_info), receipt, stream_fetcher=fetch, expected_revisions=PLAN,
            allow_unverified=fault == "override")

    if fault == "omitted":
        receipt = replace(receipt, revisions=receipt.revisions[:-1])
    if fault:
        with pytest.raises(ValueError):
            verify()
        if fault in ("omitted", "override"):
            assert not observed
    else:
        verify()
        assert observed == [ref for r in receipt.revisions for ref in (r.revision, r.result_commit)]
        assert streamed == [(r.result_commit, r.file_inventory[-1].path) for r in receipt.revisions]
        rows = json.loads(publish.publication_receipt_json(receipt))["revisions"]
        assert len(rows) == 4 and rows[-1]["shipcard_sha256"] is None
        assert rows[0]["file_inventory"][0] == dict(path="model.safetensors", byte_size=6, sha256=bytes_sha256hex(b"weight"))
        assert publish.parse_published_artifact_receipt(publish.publication_receipt_json(receipt)) == receipt


def test_campaign_refuses_prefix_and_incorrect_receipt_schema(tmp_path):
    args = SimpleNamespace(repo_type="dataset", campaign_id="pilot", path_in_repo="subdir")
    assert publish._publish_snapshot(args, None, None, []) == 2
    path = tmp_path / "receipt.json"
    path.write_text(publish.publication_receipt_json(_receipt()).replace('"byte_size"', '"size"'))
    with pytest.raises(ValueError, match="invalid publication receipt"):
        publish.load_published_artifact_receipt(path)


@pytest.mark.parametrize("fault", [None, "forged root", "missing archive", "key", "manifest", "leaves"])
def test_automated_publish_replays_evidence_before_upload(tmp_path, monkeypatch, fault, capsys):
    from functools import partial
    from prismaquant import dag_federated_protocol as wire, shipcard
    from tests.publish_hub_fixtures import _FakeHubState, _install_fake_hub

    seed = bytes(range(32))
    key = wire.ed25519_public_key(seed)
    runtime = wire.SoftwareProvenanceRef("a" * 64, "https://issuer.example.org", "builder", "b" * 64, 1, "1.0.0")
    pins = dict(manifest_sha256="1" * 64, cell_id="expert", leaf_id="w1", role="w1",
                rate_label="URTQ1_KA2_MAAAA", wire_sha256="2" * 64)
    signed = wire.ServerVerifiedReceipt(
        **pins, worker_claim_sha256="5" * 64, verified_utc_s=1700000000, full_gram_distortion=0.125,
        fp64_row_collapse_guard_passed=True, verification_mode="MODE_A_TRUSTED_REENCODE",
        trusted_producer_runtime=runtime).signed(seed)
    manifest = catalog.codec.encoded(dict(pool_id="pilot", leaves={"w1": dict(
        rate_label=signed.rate_label, wire_sha256=signed.wire_sha256, receipt_sha256=signed.sha256)}))
    root = tmp_path / "model"
    root.mkdir()
    model = _catalog("team", campaign_publisher=vars(TEAM))
    (root / "LICENSE").write_bytes(model.revision_metadata("main", CHOICE)["LICENSE"])
    (root / "config.json").write_text('{"model_type":"qwen3"}')
    (root / "model.safetensors").write_bytes(b"weights")
    shipcard.open_shipcard(root, build=dict(total_unit_count=5, trusted_pool_manifest_sha256=bytes_sha256hex(manifest)))
    archive, path = tmp_path / "receipts.jsonl", root / "shipcard.json"
    slot = shipcard.write_federated_receipt_archive(
        path, archive, [signed], verifier_public_key=key, trusted_leaves={"w1": pins},
        trusted_pool_manifest_sha256=bytes_sha256hex(manifest), trusted_pool_manifest=manifest,
        policy_digest_sha256="6" * 64, campaign_id="pilot", publisher_hf_namespace="team",
        receipt_archive_uri="hf://team/receipts.jsonl", hardware_class_summary={"sm121": 1},
        unique_pseudonymous_contributors=1)
    if fault == "forged root":
        slot = replace(slot, merkle_root_sha256="e" * 64)
        card = shipcard.load_shipcard(path)
        card["slots"]["federated_provenance"]["metrics"] = slot.to_dict()
        shipcard.write_shipcard(path, card)
    if fault == "missing archive":
        archive.unlink()
    attr = VolunteerPoolAttribution.from_shipcard_slot(slot, total_unit_count=5)
    (root / "README.md").write_bytes(model.revision_metadata("main", CHOICE, attribution=attr)["README.md"])
    config, public_key = tmp_path / "publisher.json", tmp_path / "verifier.pub"
    leaves, pool = tmp_path / "leaves.json", tmp_path / "pool.json"
    config.write_text(json.dumps(vars(TEAM)))
    public_key.write_bytes(wire.ed25519_public_key(seed[::-1]) if fault == "key" else key)
    leaves.write_text(json.dumps({"w1": dict(pins, cell_id="other") if fault == "leaves" else pins}))
    pool.write_bytes(manifest + (b" " if fault == "manifest" else b""))
    monkeypatch.setattr(publish, "verify", partial(shipcard.verify, required=["federated_provenance"]))
    state = _FakeHubState(remote={".gitattributes": b"managed", "obsolete": b"delete"})
    _install_fake_hub(monkeypatch, state)
    bindings = publish._load_hub_bindings()
    original = bindings.api_type.repo_info

    def info(api, **kwargs):
        if kwargs.get("files_metadata") is False:
            assert kwargs["revision"] == "main"
            return SimpleNamespace(sha=state.commit)
        if not kwargs.get("files_metadata"):
            return original(api, **kwargs)
        assert kwargs["revision"] == state.commit
        return SimpleNamespace(sha=state.commit, siblings=[
            SimpleNamespace(rfilename=name, size=len(data), lfs=SimpleNamespace(sha256=bytes_sha256hex(data)))
            for name, data in state.remote.items()])

    def chunks(api, repo, commit, path):
        assert commit == state.parent and path == ".gitattributes"
        yield state.remote[path]

    monkeypatch.setattr(bindings.api_type, "repo_info", info)
    monkeypatch.setattr(publish, "_hub_chunks", chunks)
    receipt_path = tmp_path / "receipt.json"
    status = publish.main([str(root), "--repo-id", "team/model", "--publisher-config", str(config),
                           "--campaign-id", "pilot", "--publication-receipt", str(receipt_path),
                           "--provenance-archive", str(archive), "--verifier-public-key", str(public_key),
                           "--trusted-leaves", str(leaves), "--trusted-pool-manifest", str(pool)])
    if fault:
        assert status != 0 and not state.events and not receipt_path.exists()
        if fault == "forged root":
            assert "Merkle root" in capsys.readouterr().err
        return
    assert status == 0
    row, = publish.load_published_artifact_receipt(receipt_path).revisions
    assert row.parent_commit == state.parent and row.result_commit == state.commit
    assert row.gate_verdict == "PASS" and row.shipcard_sha256 == bytes_sha256hex(path.read_bytes())
    assert {f.path for f in row.file_inventory} == {p.name for p in root.iterdir()} | {".gitattributes"}
