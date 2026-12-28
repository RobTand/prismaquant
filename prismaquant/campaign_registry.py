"""Trusted controller intake. Only the controller supplies HF metadata and grants approval."""
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
import sqlite3
import threading

from .contract_checks import Contract
from .trust_policy import CampaignTrustPolicy, verify_campaign_manifest_rce_safety
from .dag_federated_protocol import (
    CampaignPublisherSpec, ComputationIdentity, PublicCampaignBinding, ReleaseIdentity,
    SourceWeightIdentity, WeightFileEntry, WorkManifestV2, loads,
)
from .digests import DIRECT_ASCII_STRICT as codec
from .model_profiles.registry import profile_from_config

_check = Contract(prefix="campaign registry: ")


class CampaignStatus(StrEnum):
    PENDING_APPROVAL = "PENDING_APPROVAL"
    APPROVED = "APPROVED"
    ALREADY_PUBLISHED = "ALREADY_PUBLISHED"


@dataclass(frozen=True)
class CampaignProposal:
    binding: PublicCampaignBinding
    profile_id: str
    computation: ComputationIdentity
    version: int
    releases: tuple[ReleaseIdentity, ...]
    published: frozenset[str]
    approved_by: str | None

    @property
    def campaign_id(self):
        return self.binding.campaign_id

    @property
    def status(self) -> CampaignStatus:
        if len(self.published) == len(self.releases):
            return CampaignStatus.ALREADY_PUBLISHED
        return CampaignStatus.APPROVED if self.approved_by else CampaignStatus.PENDING_APPROVAL


def campaign_source_weight_identity(repo_id: str, file_inventory: Iterable[Mapping]) -> SourceWeightIdentity:
    """Use the canonical HF model ID and its complete tree at the pinned commit."""
    weights = []
    for entry in file_inventory:
        _check.mapping(entry, where="HF tree entry")
        name = _check.string(entry.get("path"), where="repository path")
        if name.lower().endswith(".safetensors"):
            lfs = _check.mapping(entry.get("lfs"), where=f"{name} LFS metadata")
            size = entry.get("size")
            digest = lfs.get("oid", lfs.get("sha256"))
            _check.require(lfs.get("size", size) == size and lfs.get("sha256", digest) == digest,
                           f"{name} LFS metadata differs")
            weights.append(WeightFileEntry(name, size, digest))
    return SourceWeightIdentity(repo_id, tuple(weights))


class CampaignRegistry:
    """Serialize controller transactions on one shared SQLite connection."""

    def __init__(self, db_path, *, publisher: CampaignPublisherSpec):
        _check.require(type(publisher) is CampaignPublisherSpec, "missing publisher configuration")
        self.publisher = publisher
        self._lock = threading.Lock()
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS revoked(leader TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS sources(digest TEXT PRIMARY KEY, doc BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS computations(digest TEXT PRIMARY KEY, doc BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS releases(
                digest TEXT PRIMARY KEY, computation TEXT REFERENCES computations, target REAL,
                version INTEGER, doc BLOB NOT NULL, published INTEGER NOT NULL DEFAULT 0);
            CREATE INDEX IF NOT EXISTS budgets ON releases(computation, target);
            CREATE TABLE IF NOT EXISTS proposals(
                id TEXT PRIMARY KEY, publisher BLOB, binding BLOB, profile TEXT,
                source TEXT REFERENCES sources, computation TEXT REFERENCES computations, approved_by TEXT);
            CREATE TABLE IF NOT EXISTS requests(
                campaign TEXT REFERENCES proposals, release_digest TEXT REFERENCES releases,
                PRIMARY KEY(campaign, release_digest));
        """)

    def close(self):
        with self._lock:
            self._db.close()

    def revoke_leader(self, leader_id: str):
        _check.string(leader_id, where="leader_id")
        with self._lock, self._db:
            self._db.execute("INSERT OR IGNORE INTO revoked VALUES (?)", (leader_id,))

    @contextmanager
    def _transaction(self):
        with self._lock, self._db as db:
            db.execute("BEGIN IMMEDIATE")
            leader = self.publisher.campaign_leader_id
            if db.execute("SELECT 1 FROM revoked WHERE leader=?", (leader,)).fetchone():
                raise PermissionError("campaign leader revoked")
            yield db

    def propose(self, *, repo_id: str, source_commit_sha: str, gated: bool, source_public: bool,
                target_public: bool, upstream_open_license: str, redistribution_approved: bool,
                calibration_disclosure_approved: bool, file_inventory: Iterable[Mapping],
                json_contents_by_path: Mapping[str, object], computation: ComputationIdentity,
                releases: Iterable[ReleaseIdentity], profile_id: str | None = None,
                python_contents_by_path: Mapping[str, bytes] | None = None) -> CampaignProposal:
        """Validate a complete snapshot before deduplication. A new commit needs its own approval."""
        _check.require(gated is False and source_public is True and target_public is True,
                       "both repositories must be public and the source must be ungated")
        _check.require(redistribution_approved is True and
                       _check.string(upstream_open_license, where="upstream license").lower()
                       == self.publisher.upstream_open_license.lower(), "unapproved upstream redistribution license")
        _check.require(calibration_disclosure_approved is True, "calibration disclosure requires approval")
        inventory = tuple(file_inventory)
        _check.mapping(json_contents_by_path, where="repository JSON files")
        policy = (CampaignTrustPolicy.public_default() if profile_id is None
                  else CampaignTrustPolicy.audited_profile(profile_id))
        verify_campaign_manifest_rce_safety(inventory, json_contents_by_path, policy,
                                            python_contents_by_path=python_contents_by_path)
        source = campaign_source_weight_identity(repo_id, inventory)
        config = json_contents_by_path.get("config.json")
        if isinstance(config, (bytes, str)):
            config = loads(config)
        _check.require(type(config) is dict, "missing or invalid config.json")
        profile = profile_from_config(config, allow_default_fallback=False)
        _check.require(profile_id is None or profile_id == profile.name, "audited profile differs from config.json")
        _check.require(profile.trust_remote_code is False, "profile requires remote code")
        _check.require(type(computation) is ComputationIdentity and computation.lane == "pqx"
                       and computation.source_weight_digest == source.sha256, "incorrect computation or weights")
        releases = tuple(releases)
        _check.require(releases and all(type(r) is ReleaseIdentity and r.computation_digest == computation.sha256
                                       for r in releases), "missing or unrelated release")
        requested = {r.sha256: r for r in releases}
        campaign_id = codec.sha256([self.publisher.sha256, source_commit_sha, profile.name,
                                    computation.sha256, sorted(requested)])
        binding = self.publisher.bind(campaign_id, source, source_commit_sha)
        with self._transaction() as db:
            db.execute("INSERT OR IGNORE INTO sources VALUES (?,?)", (source.sha256, source.canonical_bytes()))
            db.execute("INSERT OR IGNORE INTO computations VALUES (?,?)",
                       (computation.sha256, computation.canonical_bytes()))
            db.execute("INSERT OR IGNORE INTO proposals VALUES (?,?,?,?,?,?,NULL)",
                       (campaign_id, self.publisher.canonical_bytes(), binding.canonical_bytes(),
                        profile.name, source.sha256, computation.sha256))
            versions = dict(db.execute("SELECT target, version FROM releases WHERE computation=?",
                                       (computation.sha256,)))
            extension = max(versions.values(), default=0) + 1
            for digest, release in requested.items():
                db.execute("INSERT OR IGNORE INTO releases(digest,computation,target,version,doc) VALUES (?,?,?,?,?)",
                           (digest, computation.sha256, release.target_bpp,
                            versions.get(release.target_bpp, extension), release.canonical_bytes()))
                db.execute("INSERT OR IGNORE INTO requests VALUES (?,?)", (campaign_id, digest))
            return self._get(campaign_id)

    def get(self, campaign_id: str) -> CampaignProposal:
        with self._lock:
            return self._get(campaign_id)

    def _get(self, campaign_id: str) -> CampaignProposal:
        row = self._db.execute("""
            SELECT binding, profile, c.doc, approved_by FROM proposals p JOIN computations c ON c.digest=p.computation
            WHERE p.id=? AND publisher=?""", (campaign_id, self.publisher.canonical_bytes())).fetchone()
        _check.require(row, "unknown campaign for this publisher")
        records = self._db.execute("""
            SELECT digest, doc, version, published FROM requests JOIN releases ON release_digest=digest
            WHERE campaign=? ORDER BY digest""", (campaign_id,)).fetchall()
        return CampaignProposal(PublicCampaignBinding.parse(loads(row[0])), row[1],
                                ComputationIdentity.parse(loads(row[2])), max(r[2] for r in records),
                                tuple(ReleaseIdentity.parse(loads(r[1])) for r in records),
                                frozenset(r[0] for r in records if r[3]), row[3])

    def approve(self, campaign_id: str, *, operator_id: str) -> CampaignProposal:
        """Record explicit sign-off from the trusted operator interface."""
        _check.string(operator_id, where="operator_id")
        with self._transaction() as db:
            if self._get(campaign_id).status == CampaignStatus.PENDING_APPROVAL:
                db.execute("UPDATE proposals SET approved_by=? WHERE id=?", (operator_id, campaign_id))
            return self._get(campaign_id)

    def _approved(self, campaign_id):
        proposal = self._get(campaign_id)
        if not proposal.approved_by:
            raise PermissionError("campaign needs operator approval")
        return proposal

    def authorize_work(self, manifest: WorkManifestV2) -> None:
        """Require the exact approved binding and computation before the controller signs work."""
        _check.require(type(manifest) is WorkManifestV2, "expected a work manifest")
        with self._transaction():
            proposal = self._approved(manifest.binding.campaign_id)
            if (proposal.status != CampaignStatus.APPROVED or proposal.binding != manifest.binding
                    or proposal.computation != manifest.computation):
                raise PermissionError("manifest does not match an active campaign")

    def mark_published(self, campaign_id: str, release: ReleaseIdentity) -> CampaignProposal:
        """Record a verified publication from the trusted publisher."""
        with self._transaction() as db:
            proposal = self._approved(campaign_id)
            _check.require(type(release) is ReleaseIdentity and release in proposal.releases,
                           "release outside approved campaign")
            db.execute("UPDATE releases SET published=1 WHERE digest=?", (release.sha256,))
            return self._get(campaign_id)
