"""Reserve physical pool capacity and journal campaign cleanup in the controller ledger."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict, replace
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import time
from typing import TYPE_CHECKING, NamedTuple

from .contract_checks import Contract, strict_json_loads
from .dag_federated_contracts import (
    DatasetDurabilityCheck, PoolStorageSnapshot, check_single_reservation_accounting,
    compute_admissible_bytes, estimate_campaign_peak_bytes,
)
from .digests import DIRECT_ASCII_STRICT as codec, IncrementalSha256
from .federated_release_contracts import (
    CampaignLifecycleState as State, CampaignPublicationReceipt, DurablePruneManifest, build_durable_prune_manifest,
    PublishedFileEntry, RemoteFileObservation, RevisionPublicationReceipt,
    validate_lifecycle_transition, verify_remote_publication_receipt,
)
from .io_buffers import open_nofollow_directory
from .mount_facts import descriptor_mount_id

if TYPE_CHECKING:
    from .dag_reconciler import ControllerLedger

PublishedArtifactReceipt = CampaignPublicationReceipt
_check = Contract()
_require = _check.require
_DATASET = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*(?:/[A-Za-z0-9][A-Za-z0-9_.-]*)*")
_PAUSE = Fraction(75, 100)
_STOP = Fraction(85, 100)


def hub_chunks(api, repo_id, commit, path):
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(endpoint=api.endpoint, token=api.token)
    with fs.open(f"{repo_id}/{path}", mode="rb", revision=commit, block_size=0) as source:
        while chunk := source.read(8 * 1024 * 1024):
            yield chunk


def stream_identity(chunks):
    digest, size = IncrementalSha256(), 0
    for chunk in (chunks,) if isinstance(chunks, bytes) else chunks:
        size += len(chunk)
        digest.update(chunk)
    return size, digest.hexdigest()


def verify_published_revisions_remote(api, receipt, *, expected_revisions, stream_fetcher=None,
                                      allow_unverified=False):
    """Fetch missing LFS identities with stream_fetcher(repo_id, result_commit, path)."""
    if allow_unverified is not False or type(receipt) is not CampaignPublicationReceipt or receipt.allow_unverified:
        raise ValueError("automated publication cannot allow_unverified")

    def observations(revision):
        repo, branch, commit = revision.observation_key
        head = api.repo_info(repo_id=repo, repo_type="model", revision=branch, files_metadata=False)
        if getattr(head, "sha", None) != commit:
            raise ValueError(f"branch head differs for {repo}@{branch}")
        info = api.repo_info(repo_id=repo, repo_type="model", revision=commit, files_metadata=True)
        if getattr(info, "sha", None) != commit or getattr(info, "siblings", None) is None:
            raise ValueError(f"missing immutable inventory for {repo}@{commit}")
        files = {entry.path: entry for entry in revision.file_inventory}
        for sibling in info.siblings:
            path, size = sibling.rfilename, sibling.size
            entry = files.pop(path, None)
            if entry is None or entry.byte_size != size:
                raise ValueError(f"unexpected remote path or byte size for {repo}@{commit}/{path}")
            lfs = getattr(sibling, "lfs", None)
            sha = lfs.get("sha256") if isinstance(lfs, Mapping) else getattr(lfs, "sha256", None)
            lfs_size = lfs.get("size", size) if isinstance(lfs, Mapping) else getattr(lfs, "size", size)
            if lfs_size != size:
                raise ValueError(f"conflicting LFS byte size for {path}")
            streamed = None
            if sha is None:
                chunks = (hub_chunks(api, repo, commit, path) if stream_fetcher is None
                          else stream_fetcher(repo, commit, path))
                length, streamed = stream_identity(chunks)
                if length != size:
                    raise ValueError(f"wrong streamed byte size for {path}")
            yield RemoteFileObservation(path, size, sha, streamed)

    verify_remote_publication_receipt(receipt, {r.observation_key: observations(r) for r in receipt.revisions},
                                      expected_revisions=expected_revisions)


def publication_receipt_json(receipt: PublishedArtifactReceipt) -> str:
    if type(receipt) is not PublishedArtifactReceipt:
        raise ValueError("invalid publication receipt")
    return codec.text(asdict(receipt))


def parse_published_artifact_receipt(raw: str | bytes) -> PublishedArtifactReceipt:
    data = strict_json_loads(raw, duplicate=ValueError, constant=ValueError)
    try:
        def revision(row):
            files = tuple(PublishedFileEntry(**entry) for entry in row.pop("file_inventory"))
            return RevisionPublicationReceipt(**row, file_inventory=files)

        revisions = tuple(revision(row) for row in data.pop("revisions"))
        return PublishedArtifactReceipt(**data, revisions=revisions)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("invalid publication receipt") from exc


def _dataset(name, *, pool=False):
    _check.string(name, where="dataset", pattern=_DATASET)
    _require(".." not in name and "shared" not in name.split("/") and ("/" not in name) == pool,
             "expected a pool root" if pool else "expected a dedicated campaign dataset")
    return name


def _path(path):
    path = Path(_check.absolute_posix_path(os.fspath(path), where="campaign path"))
    _require(not any(path.is_relative_to(root) for root in ("/storage_pool/shared", "/mnt/shared")),
             "shared campaign path")
    return path


def _disk_snapshot(name):
    dataset, _, suffix = _check.string(name, where="snapshot").partition("@")
    _require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]*", suffix) and ".." not in suffix, "invalid snapshot")
    return _dataset(dataset)


def _output(argv):
    return subprocess.run(argv, shell=False, check=True, capture_output=True, text=True).stdout


def _properties(dataset, keys):
    raw = _output(["zfs", "get", "-Hp", "-o", "property,value", keys, dataset])
    rows = raw.splitlines()
    data = dict(row.split("\t") for row in rows)
    _require(len(rows) == len(data) and data.keys() == set(keys.split(",")), "invalid ZFS properties")
    for key in data.keys() - {"sync"}:
        _require(re.fullmatch("[0-9]+", data[key]), f"invalid ZFS {key}")
        data[key] = int(data[key])
    return data


def default_zfs_storage_probe(dataset):
    data = _properties(_dataset(dataset), "used,available,quota,sync")
    _require(data["quota"] > 0 and data["sync"] == "standard", "require a quota and sync=standard")
    return data


class WriterMount(NamedTuple):
    target: str
    source: str
    fstype: str = "zfs"
    options: str = "rw"


def default_findmnt_probe(path):
    raw = _output(["findmnt", "-J", "-T", str(_path(path))])
    row, = strict_json_loads(raw, duplicate=ValueError, constant=ValueError)["filesystems"]
    return WriterMount(row["target"], row["source"], row["fstype"], row["options"])


def default_zfs_snapshot_exists(snapshot_name):
    _disk_snapshot(snapshot_name)
    return _output(["zfs", "list", "-H", "-t", "snapshot", "-o", "name", snapshot_name]).splitlines() == [snapshot_name]


def _mount(path, expected, probe):
    _dataset(expected)
    path = _path(path)
    target, source, fstype, options = WriterMount(*probe(str(path)))
    target = _path(target)
    if fstype in ("nfs", "nfs4"):
        source = source.split(":/", 1)[-1]
    _require(fstype in ("zfs", "nfs", "nfs4") and "rw" in options.split(",")
             and path.is_relative_to(target) and source == expected, "wrong mounted dataset")
    return target


def probe_pool_storage(pool_name, *, used_available_probe=None, **limits) -> PoolStorageSnapshot:
    """Measure physical bytes at the pool root. The quota applies to its child dataset."""
    _dataset(pool_name, pool=True)
    if used_available_probe is None:
        data = _properties(pool_name, "used,available")
        used, available = data["used"], data["available"]
    else:
        used, available = used_available_probe(pool_name)
    _check.integer(available, where="available", minimum=0)
    return PoolStorageSnapshot(pool_name=pool_name, pool_total_bytes=used + available, pool_used_bytes=used,
                               outstanding_unmaterialized_claims_bytes=0, **limits)


def verify_writer_mount_durability(
    target, *, output_bytes, expected_source_dataset: str, sync_probe=None,
    findmnt_probe=default_findmnt_probe, stat_probe=os.stat,
) -> DatasetDurabilityCheck:
    mounted = _mount(target, expected_source_dataset, findmnt_probe)
    sync = (sync_probe(expected_source_dataset) if sync_probe else
            default_zfs_storage_probe(expected_source_dataset)["sync"])
    return DatasetDurabilityCheck(
        zfs_sync_property=sync, expected_mount_target=os.fspath(target), findmnt_target=str(mounted),
        st_dev=stat_probe(os.fspath(target)).st_dev, parent_st_dev=stat_probe(os.path.dirname(target)).st_dev,
        output_bytes=output_bytes, expected_source_dataset=expected_source_dataset,
        mounted_source_dataset=expected_source_dataset,
    )


def pool_pressure_state(used_bytes: int, total_bytes: int, *, pause_fraction: Fraction = _PAUSE,
                        stop_fraction: Fraction = _STOP) -> str:
    _check.integer(total_bytes, where="total_bytes", minimum=1)
    _check.integer(used_bytes, where="used_bytes", minimum=0, maximum=total_bytes)
    _require(isinstance(pause_fraction, Fraction) and isinstance(stop_fraction, Fraction)
             and 0 < pause_fraction < stop_fraction <= 1, "invalid pool thresholds")
    used = Fraction(used_bytes, total_bytes)
    return "STOP" if used >= stop_fraction else "PAUSE" if used >= pause_fraction else "ADMIT"


@contextmanager
def _transaction(db):
    db.execute("BEGIN IMMEDIATE")
    with db:
        yield


class CampaignDiskGovernor:
    """Share one physical reservation for each dataset-relative file."""

    def __init__(self, ledger: ControllerLedger, campaign_root, *, expected_source_dataset,
                 findmnt_probe=default_findmnt_probe, usage=None):
        from .dag_reconciler import filesystem_usage

        self.ledger, self.db = ledger, ledger.db
        self.root = _path(Path(campaign_root).absolute())
        self.dataset, self.probe = _dataset(expected_source_dataset), findmnt_probe
        self.pool = self.dataset.split("/")[0]
        self.mount = _mount(self.root, self.dataset, self.probe)
        self.fs_key = (usage or filesystem_usage)(str(self.root)).device_id
        with _transaction(self.db):
            self.db.execute("""CREATE TABLE IF NOT EXISTS campaign_disk(
                campaign TEXT PRIMARY KEY, dataset TEXT, pool TEXT, fs_key TEXT, peak INTEGER, written INTEGER DEFAULT 0,
                root TEXT, root_identity TEXT, state TEXT, updated REAL, previous TEXT, plan TEXT,
                snapshot_ready INTEGER DEFAULT 0, receipt TEXT, expected_revisions TEXT, verified_sha256 TEXT)""")
            self.db.execute("""CREATE TABLE IF NOT EXISTS campaign_files(
                dataset TEXT, path TEXT, campaign TEXT, peak INTEGER, written INTEGER,
                PRIMARY KEY(dataset,path,campaign))""")
            self.db.execute("""CREATE VIEW IF NOT EXISTS campaign_reservations AS
                WITH shared AS (SELECT MIN(campaign) AS campaign, MAX(peak-written) AS remaining
                                FROM campaign_files GROUP BY dataset,path)
                SELECT campaign,pool,fs_key,peak-written+COALESCE(SUM(remaining),0) AS reserved_bytes
                FROM campaign_disk LEFT JOIN shared USING(campaign) WHERE pool IS NOT NULL GROUP BY campaign""")

    def _relative(self, path):
        path = _path(_path(path).resolve())
        parent = path.parent
        while not parent.exists():
            parent = parent.parent
        mount = _mount(parent, self.dataset, self.probe)
        return path.relative_to(mount).as_posix()

    def outstanding_bytes(self, pool):
        _dataset(pool, pool=True)
        return self.ledger.reserved(self.fs_key if pool == self.pool else pool)

    def admissible_bytes(self, snapshot: PoolStorageSnapshot, *, reconciler_subtraction_bytes=0):
        _require(snapshot.pool_name == self.pool, "wrong pool for campaign dataset")
        outstanding = self.outstanding_bytes(snapshot.pool_name)
        if not snapshot.outstanding_unmaterialized_claims_bytes:
            snapshot = replace(snapshot, outstanding_unmaterialized_claims_bytes=outstanding)
        check_single_reservation_accounting(snapshot, ledger_unmaterialized_bytes=outstanding,
                                            reconciler_subtraction_bytes=reconciler_subtraction_bytes)
        return compute_admissible_bytes(snapshot)

    def refcount(self, path, *, excluding=None):
        return self._refcount(self._relative(path), excluding)

    def _refcount(self, key, excluding):
        return self.db.execute("SELECT COUNT(*) FROM campaign_files WHERE dataset=? AND path=? AND campaign IS NOT ?",
                               (self.dataset, key, excluding)).fetchone()[0]

    def reserve(self, campaign_id, snapshot, *, base_weight_path=None, sidecars=None, **demand):
        _check.string(campaign_id, where="campaign_id")
        peak = estimate_campaign_peak_bytes(base_weight_refcount=1, **demand)
        shared = {}
        for path, size in (sidecars or {}).items():
            key = self._relative(path)
            _require(key not in shared, "duplicate shared path")
            shared[key] = _check.integer(size, where="sidecar bytes", minimum=1)
        if base_weight_path is not None:
            key = self._relative(base_weight_path)
            _require(key not in shared, "duplicate shared path")
            shared[key] = demand["base_weight_bytes"]
            peak -= shared[key]
        total = peak + sum(shared.values())
        with self.ledger.controller(), _transaction(self.db):
            sample = snapshot() if callable(snapshot) else snapshot
            _require(_dataset(sample.pool_name, pool=True) == self.pool, "wrong pool for campaign dataset")
            self.db.execute("INSERT OR IGNORE INTO campaign_disk(campaign,dataset) VALUES (?,?)",
                            (campaign_id, self.dataset))
            dataset, existing, state = self.db.execute(
                "SELECT dataset,peak,state FROM campaign_disk WHERE campaign=?", (campaign_id,)).fetchone()
            _require(dataset == self.dataset and state != State.PRUNED, "wrong campaign dataset or state")
            if existing is not None:
                files = dict(self.db.execute("SELECT path,peak FROM campaign_files WHERE campaign=?", (campaign_id,)))
                _require((existing, files) == (peak, shared), "campaign reservation changed")
                return total
            pressure = pool_pressure_state(sample.pool_used_bytes, sample.pool_total_bytes)
            _require(pressure == "ADMIT", f"{self.pool} pressure {pressure}")
            before = self.ledger.reserved(self.fs_key)
            available = min(self.admissible_bytes(sample),
                            int(sample.pool_total_bytes * _PAUSE) - sample.pool_used_bytes - before)
            for path, size in shared.items():
                current = self.db.execute("SELECT peak,written FROM campaign_files WHERE dataset=? AND path=?",
                                          (self.dataset, path)).fetchone()
                _require(not current or current[0] == size, "shared file identity changed")
                self.db.execute("INSERT INTO campaign_files VALUES (?,?,?,?,?)",
                                (self.dataset, path, campaign_id, size, current[1] if current else 0))
            self.db.execute("UPDATE campaign_disk SET pool=?,fs_key=?,peak=? WHERE campaign=?",
                            (self.pool, self.fs_key, peak, campaign_id))
            needed = self.ledger.reserved(self.fs_key) - before
            _require(needed <= available, f"{self.pool} needs {needed} bytes, available {available}")
        return total

    def set_materialized(self, pool, campaign_id, written_bytes, *, path=None):
        written = _check.integer(written_bytes, where="written_bytes", minimum=0)
        _require(pool == self.pool, "wrong pool")
        with _transaction(self.db):
            if path is None:
                changed = self.db.execute("""UPDATE campaign_disk SET written=? WHERE dataset=? AND campaign=?
                                             AND peak>=?""", (written, self.dataset, campaign_id, written))
            else:
                key = self._relative(path)
                changed = self.db.execute("""UPDATE campaign_files SET written=? WHERE dataset=? AND path=? AND EXISTS
                    (SELECT 1 FROM campaign_files WHERE dataset=? AND path=? AND campaign=? AND peak>=?)""",
                    (written, self.dataset, key, self.dataset, key, campaign_id, written))
            _require(changed.rowcount, "invalid materialized claim")

    @staticmethod
    def _check_receipt(campaign_id, receipt, plan):
        _require(type(receipt) is CampaignPublicationReceipt and receipt.campaign_id == campaign_id
                 and receipt.allow_unverified is False, "missing or mismatched publication receipt")
        _require(_release_plan((r.repo_id, r.revision) for r in receipt.revisions) == plan,
                 "receipt differs from the sealed release plan")

    def _publication(self, campaign_id, *, verified):
        row = self.db.execute("""SELECT receipt,expected_revisions,verified_sha256,state FROM campaign_disk
                                 WHERE campaign=? AND dataset=?""", (campaign_id, self.dataset)).fetchone()
        _require(row and row[0] and row[1], "missing persisted publication evidence")
        raw, plan, evidence, state = row
        allowed = (State.REMOTE_VERIFIED, State.PRUNE_PENDING) if verified else (State.PUBLISHED,)
        _require(state in allowed, "wrong publication state")
        receipt = parse_published_artifact_receipt(raw)
        self._check_receipt(campaign_id, receipt, plan)
        digest = codec.sha256([raw, plan])
        _require(not verified or evidence == digest, "remote verification evidence differs")
        return receipt, raw, plan, digest

    def verify_remote(self, campaign_id, verifier, *, stream_fetcher=None, clock=time.time):
        """Commit the remote check only if the same publication is still pending."""
        receipt, raw, plan, digest = self._publication(campaign_id, verified=False)
        verify_published_revisions_remote(verifier, receipt, expected_revisions=map(tuple, json.loads(plan)),
                                          stream_fetcher=stream_fetcher)
        with _transaction(self.db):
            changed = self.db.execute("""UPDATE campaign_disk SET verified_sha256=?,previous=state,state=?,updated=?
                WHERE campaign=? AND dataset=? AND state=? AND receipt=? AND expected_revisions=?""",
                (digest, State.REMOTE_VERIFIED, clock(), campaign_id, self.dataset, State.PUBLISHED, raw, plan))
            _require(changed.rowcount == 1, "publication changed during remote verification")
        return State.REMOTE_VERIFIED

    def _release(self, campaign_id):
        self.db.execute("DELETE FROM campaign_files WHERE dataset=? AND campaign=?", (self.dataset, campaign_id))
        self.db.execute("""UPDATE campaign_disk SET pool=NULL,peak=NULL,written=0 WHERE dataset=? AND campaign=?""",
                        (self.dataset, campaign_id))

    def release(self, pool, campaign_id):
        _require(pool == self.pool, "wrong pool")
        with _transaction(self.db):
            self._release(campaign_id)


def _release_plan(revisions):
    _require(revisions is not None, "missing sealed release plan")
    plan = tuple(revisions)
    _require(plan and all(type(pair) is tuple and len(pair) == 2 and all(type(s) is str and s for s in pair)
                          for pair in plan) and len(set(plan)) == len(plan), "invalid sealed release plan")
    return codec.text(sorted(plan))


class CampaignLifecycleController:
    """Keep the publication evidence and prune plan after releasing the disk reservation."""

    def __init__(self, ledger: ControllerLedger, campaign_id, campaign_root, *, expected_source_dataset,
                 findmnt_probe=default_findmnt_probe, clock=time.time):
        self.governor = CampaignDiskGovernor(ledger, campaign_root, expected_source_dataset=expected_source_dataset,
                                             findmnt_probe=findmnt_probe)
        self.db, self.clock = ledger.db, clock
        self.campaign_id = _check.string(campaign_id, where="campaign_id")
        self.root, self.dataset = self.governor.root, self.governor.dataset
        identity, self.device = self._root_identity()
        with _transaction(self.db):
            self.db.execute("INSERT OR IGNORE INTO campaign_disk(campaign,dataset) VALUES (?,?)",
                            (campaign_id, self.dataset))
            self.db.execute("""UPDATE campaign_disk SET root=?,root_identity=?,state=?,updated=?
                               WHERE campaign=? AND dataset=? AND root IS NULL""",
                            (str(self.root), codec.text(identity), State.STAGED, clock(), campaign_id, self.dataset))
            root, saved = self._read("root,root_identity")
            _require(root == str(self.root) and saved and json.loads(saved)[:2] == identity[:2], "campaign root changed")
        self.inode = identity[1]

    def _identity(self, info):
        return [self.dataset, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]

    def _root_identity(self):
        fd = open_nofollow_directory(self.root)
        try:
            _require(_mount(self.root, self.dataset, self.governor.probe) == self.governor.mount,
                     "campaign mount changed")
            info = os.fstat(fd)
            return self._identity(info), info.st_dev
        finally:
            os.close(fd)

    def _read(self, columns):
        return self.db.execute(f"SELECT {columns} FROM campaign_disk WHERE campaign=?",
                               (self.campaign_id,)).fetchone()

    @property
    def state(self):
        return State(self._read("state")[0])

    def _save(self, target):
        self.db.execute("UPDATE campaign_disk SET previous=state,state=?,updated=? WHERE campaign=?",
                        (target, self.clock(), self.campaign_id))
        return target

    def transition(self, target=None, *, publish_outcome_unknown=False):
        with _transaction(self.db):
            current = self.state
            _require(target not in (State.PUBLISHED, State.REMOTE_VERIFIED, State.PRUNE_PENDING,
                                    State.PRUNED, State.PAUSED_STALE), "use the dedicated lifecycle operation")
            target = State.HOLD_OPERATOR_AUDIT if publish_outcome_unknown else State(target)
            validate_lifecycle_transition(current, target, publish_outcome_unknown=publish_outcome_unknown)
            return current if current == target else self._save(target)

    def publish(self, receipt, expected_revisions):
        """Seal the release plan before calling a publisher that can lose its acknowledgement."""
        plan = _release_plan(expected_revisions)
        with _transaction(self.db):
            _require(self.state == State.RELEASE_VERIFIED, "release is not ready to publish")
            self.db.execute("UPDATE campaign_disk SET expected_revisions=? WHERE campaign=?", (plan, self.campaign_id))
            self._save(State.HOLD_OPERATOR_AUDIT)
        receipt = receipt() if callable(receipt) else receipt
        self.reconcile_publication(published=True, receipt=receipt)
        return receipt

    def reconcile_publication(self, *, published: bool, receipt=None, expected_revisions=None):
        with _transaction(self.db):
            _require(self.state == State.HOLD_OPERATOR_AUDIT and type(published) is bool,
                     "operator must resolve a publication hold")
            if not published:
                self.db.execute("""UPDATE campaign_disk SET receipt=NULL,expected_revisions=NULL,
                                   verified_sha256=NULL WHERE campaign=?""", (self.campaign_id,))
                return self._save(State.RELEASE_VERIFIED)
            saved, = self._read("expected_revisions")
            plan = saved if expected_revisions is None else _release_plan(expected_revisions)
            _require(saved in (None, plan), "cannot replace the sealed release plan")
            self.governor._check_receipt(self.campaign_id, receipt, plan)
            self.db.execute("""UPDATE campaign_disk SET receipt=?,expected_revisions=?,verified_sha256=NULL
                               WHERE campaign=?""", (publication_receipt_json(receipt), plan, self.campaign_id))
            return self._save(State.PUBLISHED)

    def verify_remote(self, verifier, *, stream_fetcher=None):
        return self.governor.verify_remote(self.campaign_id, verifier, stream_fetcher=stream_fetcher, clock=self.clock)

    def pause_if_stale(self):
        with _transaction(self.db):
            state, updated = self._read("state,updated")
            current = State(state)
            if current in (State.STAGED, State.INGESTED, State.VERIFIED, State.ACCEPTED, State.SEALED,
                           State.RELEASE_VERIFIED) and self.clock() - updated >= 72 * 3600:
                validate_lifecycle_transition(current, State.PAUSED_STALE)
                return self._save(State.PAUSED_STALE)
            return current

    def record_activity(self):
        self.db.execute("UPDATE campaign_disk SET updated=? WHERE campaign=?", (self.clock(), self.campaign_id))

    def resume(self):
        with _transaction(self.db):
            _require(self.state == State.PAUSED_STALE, "campaign is not paused")
            return self._save(State(self._read("previous")[0]))

    @property
    def manifest(self):
        raw = self._read("plan")[0]
        if raw is not None:
            data = json.loads(raw)["manifest"]
            return DurablePruneManifest(**dict(data, paths=tuple(data["paths"])))

    @contextmanager
    def _member(self, path):
        fd = open_nofollow_directory(self.root)
        try:
            root = os.fstat(fd)
            _require((root.st_dev, root.st_ino) == (self.device, self.inode), "campaign root changed")
            *parents, name = path.split("/")
            mount = descriptor_mount_id(fd) if parents else None
            for part in parents:
                parent, fd = fd, os.open(part, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                os.close(parent)
                _require(descriptor_mount_id(fd) == mount, "nested mount in campaign")
            try:
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                identity = None
            else:
                _require(stat.S_ISREG(info.st_mode) and info.st_dev == root.st_dev,
                         "prune requires a regular campaign file")
                identity = self._identity(info)
            yield fd, name, identity
        finally:
            os.close(fd)

    def _references(self, path):
        key = (self.root / path).relative_to(self.governor.mount).as_posix()
        return self.governor._refcount(key, self.campaign_id)

    def plan_and_execute_prune(self, candidates=(), *, grace_snapshot_name=None, snapshot, grace_days=7,
                               snapshot_exists=default_zfs_snapshot_exists):
        """Persist the plan before snapshot creation. Recheck evidence on each retry."""
        with _transaction(self.db):
            current = self.state
            if current == State.PRUNED:
                return self.manifest
            _require(current in (State.REMOTE_VERIFIED, State.PRUNE_PENDING), "prune requires remote verification")
            self.governor._publication(self.campaign_id, verified=True)
            root, device = self._root_identity()
            _require((device, root[1]) == (self.device, self.inode), "campaign root changed")
            if current == State.PRUNE_PENDING:
                plan = self.manifest
                _require(grace_snapshot_name in (None, plan.grace_snapshot_name), "grace snapshot changed")
                supplied = tuple(candidates)
                replay = build_durable_prune_manifest(self.campaign_id, current, supplied,
                                                      plan.grace_snapshot_name, plan.grace_days)
                _require(set(plan.paths).intersection(c.path for c in supplied) <= set(replay.paths),
                         "prune candidate is now protected")
            else:
                checked = (replace(c, cross_campaign_refcount=c.cross_campaign_refcount or self._references(c.path))
                           for c in candidates)
                plan = build_durable_prune_manifest(self.campaign_id, current, checked, grace_snapshot_name, grace_days)
                identities = {}
                for path in plan.paths:
                    with self._member(path) as (_, _, identity):
                        _require(identity is not None, f"missing prune candidate {path}")
                        identities[path] = identity
                self.db.execute("UPDATE campaign_disk SET plan=?,root_identity=? WHERE campaign=?",
                                (codec.text(dict(manifest=asdict(plan), identities=identities)),
                                 codec.text(root), self.campaign_id))
                self._save(State.PRUNE_PENDING)
            _require(plan.campaign_id == self.campaign_id and _disk_snapshot(plan.grace_snapshot_name) == self.dataset,
                     "wrong grace snapshot dataset")
            raw, ready, saved = self._read("plan,snapshot_ready,root_identity")
            if json.loads(saved) != root:
                # A completed unlink changes the parent directory even if the transaction rolls back.
                first = next((path for path in plan.paths if "/" not in path), None)
                _require(ready and first, "campaign root changed since prune planning")
                with self._member(first) as (_, _, identity):
                    _require(identity is None, "campaign root changed since prune planning")
        if not ready:
            _require(snapshot(plan.grace_snapshot_name, plan.grace_days) is not False, "snapshot failed")
        _require(snapshot_exists(plan.grace_snapshot_name) is True, "grace snapshot is missing")
        self.db.execute("UPDATE campaign_disk SET snapshot_ready=1 WHERE campaign=?", (self.campaign_id,))
        identities = json.loads(raw)["identities"]
        with _transaction(self.db):
            if self.state == State.PRUNED:
                return plan
            _require(self.state == State.PRUNE_PENDING and self._read("plan") == (raw,), "prune plan changed")
            self.governor._publication(self.campaign_id, verified=True)
            _require(self._root_identity() == (root, self.device), "campaign root changed during snapshot")
            for path in plan.paths:
                with self._member(path) as (fd, name, identity):
                    if identity is not None:
                        _require(identity == identities[path], f"prune candidate changed at {path}")
                        _require(not self._references(path), "new cross-campaign reference")
                        os.unlink(name, dir_fd=fd)
                    os.fsync(fd)
            self.governor._release(self.campaign_id)
            self._save(State.PRUNED)
        return plan
