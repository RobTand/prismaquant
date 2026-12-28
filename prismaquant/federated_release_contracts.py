"""Pure contracts for volunteer evidence, public releases and campaign cleanup."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
import re
from types import MappingProxyType

from .contract_checks import Contract
from .digests import DIRECT_ASCII_STRICT, DIRECT_UTF8_STRICT, bytes_sha256digest

LEAF_DOMAIN = b"pq.fed.merkle.leaf.v1\x00"
NODE_DOMAIN = b"pq.fed.merkle.node.v1\x00"
SHIPCARD_FEDERATED_SLOT_NAME = "federated_provenance"
SHIPCARD_FEDERATED_SLOT_MAX_BYTES = 8192
_SHIPCARD_MAX_BYTES = 256 * 1024
_check = Contract(prefix="federated release: ")
_require = _check.require
_namespace = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9_-]*[A-Za-z0-9])?")
_token = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*")
_snapshot = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]*@[A-Za-z0-9][A-Za-z0-9_.:-]*")
_commit = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


@dataclass(frozen=True)
class MerkleLeafInput:
    evidence_layer: str
    cell_id: str
    trusted_wire_sha256: str
    server_receipt_sha256: str
    acceptance_mode: str
    verified_utc_s: int

    def __post_init__(self) -> None:
        _require(type(self.evidence_layer) is str and self.evidence_layer == "verified_by_server",
                 "requires verified_by_server")
        _check.string(self.cell_id, where="cell_id")
        _check.sha256(self.trusted_wire_sha256, where="trusted_wire_sha256")
        _check.sha256(self.server_receipt_sha256, where="server_receipt_sha256")
        _check.string(self.acceptance_mode, where="acceptance_mode", pattern=_token)
        _check.integer(self.verified_utc_s, where="verified_utc_s", minimum=0)

    def _digest(self) -> bytes:
        return bytes_sha256digest(LEAF_DOMAIN + DIRECT_UTF8_STRICT.encoded(vars(self)))


@dataclass(frozen=True)
class InclusionProof:
    index: int
    leaf_count: int
    siblings: tuple[str, ...]  # Leaf to root, without padding.


def _node(count: int, left: bytes, right: bytes) -> bytes:
    # Bind the subtree size so a proof cannot change the declared tree shape.
    return bytes_sha256digest(NODE_DOMAIN + count.to_bytes(8, "big") + left + right)


def _split(count: int) -> int:
    """Largest power of two below count. Never duplicate the last leaf."""
    return 1 << ((count - 1).bit_length() - 1)


def _tree(leaves: Sequence[MerkleLeafInput], index: int) -> tuple[str, tuple[str, ...]]:
    _require(len(leaves), "empty tree")
    _require(all(type(leaf) is MerkleLeafInput for leaf in leaves), "invalid evidence")
    _require(len({leaf.cell_id for leaf in leaves}) == len(leaves), "duplicate cell")
    siblings = []

    def visit(start: int, count: int) -> bytes:
        if count == 1:
            return leaves[start]._digest()
        split = _split(count)
        left = visit(start, split)
        right = visit(start + split, count - split)
        if start <= index < start + count:
            siblings.append((right if index < start + split else left).hex())
        return _node(count, left, right)

    root = visit(0, len(leaves))
    return root.hex(), tuple(siblings)


def build_provenance_merkle_tree(leaves: Sequence[MerkleLeafInput]) -> str:
    """Return the lowercase root in signed archive order."""
    return _tree(leaves, -1)[0]


def build_inclusion_proof(leaves: Sequence[MerkleLeafInput], index: int) -> InclusionProof:
    _check.integer(index, where="index", minimum=0, maximum=len(leaves) - 1)
    return InclusionProof(index, len(leaves), _tree(leaves, index)[1])


def verify_inclusion_proof(
    leaf: MerkleLeafInput, proof: InclusionProof, expected_root: str,
) -> bool:
    if type(leaf) is not MerkleLeafInput or type(proof) is not InclusionProof:
        return False
    try:
        count = _check.integer(proof.leaf_count, where="leaf_count", minimum=1)
        index = _check.integer(proof.index, where="index", minimum=0, maximum=count - 1)
        path = []
        while count > 1:
            split = _split(count)
            path.append((count, index < split))
            if index < split:
                count = split
            else:
                index -= split
                count -= split
        digest = leaf._digest()
        for (size, on_left), sibling in zip(reversed(path), proof.siblings, strict=True):
            other = bytes.fromhex(_check.sha256(sibling, where="sibling"))
            digest = _node(size, digest, other) if on_left else _node(size, other, digest)
        return digest.hex() == expected_root
    except (TypeError, ValueError):
        return False


def check_shipcard_total_budget(shipcard_bytes: int, slot_bytes: int) -> None:
    """Use the serialized card size before padding to 262,144 bytes.

    Include the slot key, separators and final newline in shipcard_bytes.
    Count the 8 KiB slot payload only in slot_bytes.
    """
    _check.integer(shipcard_bytes, where="shipcard_bytes", minimum=0)
    _check.integer(slot_bytes, where="slot_bytes", minimum=0, maximum=SHIPCARD_FEDERATED_SLOT_MAX_BYTES)
    _require(shipcard_bytes + slot_bytes <= _SHIPCARD_MAX_BYTES, "shipcard exceeds 256 KiB")


_pii = re.compile(
    r"[\w.+-]@[\w.-]|(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)"
    r"|(?<![\w:])(?:(?:[\da-f]{1,4}:){7}|(?:[\da-f]{1,4}:){1,6}:(?:[\da-f]{1,4}:){0,5})"
    r"[\da-f]{1,4}(?![\w:])", re.IGNORECASE,
)
_archive_ref = re.compile(r"(?:(?:https|hf|s3|r2)://)?[A-Za-z0-9._+/-]+")


def _public_summary(
    campaign: str, namespace: str, mode: str, archive: str, classes: Mapping[str, int], count: int,
    contributors: int,
) -> Mapping[str, int]:
    _check.integer(count, where="verified count", minimum=0)
    _check.integer(contributors, where="contributors", minimum=0, maximum=count)
    _check.string(campaign, where="campaign_id", pattern=_token)
    _check.string(namespace, where="publisher_hf_namespace", pattern=_namespace)
    _check.string(mode, where="acceptance_mode", pattern=_token)
    _check.string(archive, where="archive", pattern=_archive_ref)
    _check.mapping(classes, where="hardware classes")
    for name, units in classes.items():
        _check.string(name, where="hardware class", pattern=_token)
        _check.integer(units, where="hardware count", minimum=1)
    _require(sum(classes.values()) == count, "hardware counts differ from verified count")
    _require(not _pii.search(" ".join((campaign, namespace, mode, archive, *classes))), "PII in summary")
    return MappingProxyType(dict(sorted(classes.items())))


@dataclass(frozen=True)
class ShipcardFederatedEvidenceSlot:
    schema_version: int
    campaign_id: str
    acceptance_mode: str
    merkle_root_sha256: str
    verified_leaf_count: int
    policy_digest_sha256: str
    receipt_archive_sha256: str
    receipt_archive_byte_size: int
    receipt_archive_uri: str
    trusted_pool_manifest_sha256: str
    hardware_class_summary: Mapping[str, int]
    publisher_hf_namespace: str
    unique_pseudonymous_contributors: int

    def __post_init__(self) -> None:
        _check.integer(self.schema_version, where="schema_version", minimum=1, maximum=1)
        _check.integer(self.verified_leaf_count, where="verified_leaf_count", minimum=1)
        _check.integer(self.receipt_archive_byte_size, where="receipt_archive_byte_size", minimum=1)
        for name, value in vars(self).items():
            if name.endswith("_sha256"):
                _check.sha256(value, where=name)
        summary = _public_summary(
            self.campaign_id, self.publisher_hf_namespace, self.acceptance_mode,
            self.receipt_archive_uri, self.hardware_class_summary, self.verified_leaf_count,
            self.unique_pseudonymous_contributors,
        )
        object.__setattr__(self, "hardware_class_summary", summary)
        check_shipcard_total_budget(0, len(self.encoded()))

    def to_dict(self) -> dict[str, object]:
        return dict(vars(self), hardware_class_summary=dict(self.hardware_class_summary))

    def encoded(self) -> bytes:
        return DIRECT_ASCII_STRICT.encoded(self.to_dict())


@dataclass(frozen=True)
class PublisherIdentityConfig:
    hf_namespace: str
    licensor_name: str
    organization_display_name: str
    contact_url: str

    def __post_init__(self) -> None:
        _check.string(self.hf_namespace, where="hf_namespace", pattern=_namespace)
        _check.string(self.licensor_name, where="licensor_name")
        _check.string(self.organization_display_name, where="organization_display_name")
        _check.string(self.contact_url, where="contact_url", pattern=re.compile(r"(?:https://|mailto:)\S+"))

    @classmethod
    def default_rdtand(cls) -> PublisherIdentityConfig:
        return cls("rdtand", "Robert Tand", "PrismaQuant", "mailto:robert.tand@icloud.com")


def render_weights_license_header(
    base_template: str, publisher: PublisherIdentityConfig, *, repository: str | None = None,
) -> str:
    """Fill the publisher fields and optionally the repository name in the license."""
    default = PublisherIdentityConfig.default_rdtand()
    replacements = {
        default.licensor_name: publisher.licensor_name,
        default.hf_namespace: publisher.hf_namespace,
        default.contact_url.removeprefix("mailto:"): publisher.contact_url.removeprefix("mailto:"),
        **{f"<{key}>": value for key, value in vars(publisher).items()},
    }
    if repository is not None:
        replacements["<repository>"] = _check.string(repository, where="repository", pattern=_token)
    rendered = re.sub("|".join(map(re.escape, replacements)), lambda m: replacements[m[0]], base_template)
    _require(publisher.licensor_name in rendered and f"huggingface.co/{publisher.hf_namespace}/" in rendered,
             "license lacks publisher identity")
    if publisher.hf_namespace != default.hf_namespace:
        _require((default.licensor_name in publisher.licensor_name or default.licensor_name not in rendered)
                 and f"/{default.hf_namespace}/" not in rendered
                 and default.contact_url.removeprefix("mailto:") not in rendered, "stale license identity")
    return rendered


def validate_weights_license_header(
    license_text: str, base_template: str, publisher: PublisherIdentityConfig, *, repository: str | None = None,
) -> None:
    _require(license_text == render_weights_license_header(base_template, publisher, repository=repository),
             "license differs from publisher template")


@dataclass(frozen=True)
class VolunteerPoolAttribution:
    campaign_id: str
    verified_unit_count: int
    total_unit_count: int
    participating_hardware_classes: Mapping[str, int]
    unique_pseudonymous_contributors: int
    provenance_merkle_root: str
    receipt_archive_ref: str
    acceptance_mode: str
    publisher_hf_namespace: str

    def __post_init__(self) -> None:
        summary = _public_summary(
            self.campaign_id, self.publisher_hf_namespace, self.acceptance_mode,
            self.receipt_archive_ref, self.participating_hardware_classes, self.verified_unit_count,
            self.unique_pseudonymous_contributors,
        )
        object.__setattr__(self, "participating_hardware_classes", summary)
        _check.integer(self.total_unit_count, where="total_unit_count", minimum=self.verified_unit_count)
        _check.sha256(self.provenance_merkle_root, where="provenance_merkle_root")

    @classmethod
    def from_shipcard_slot(
        cls, slot: ShipcardFederatedEvidenceSlot, *, total_unit_count: int,
    ) -> VolunteerPoolAttribution:
        _require(type(slot) is ShipcardFederatedEvidenceSlot, "invalid federated slot")
        return cls(
            campaign_id=slot.campaign_id, verified_unit_count=slot.verified_leaf_count,
            total_unit_count=total_unit_count, participating_hardware_classes=slot.hardware_class_summary,
            unique_pseudonymous_contributors=slot.unique_pseudonymous_contributors,
            provenance_merkle_root=slot.merkle_root_sha256, receipt_archive_ref=slot.receipt_archive_uri,
            acceptance_mode=slot.acceptance_mode, publisher_hf_namespace=slot.publisher_hf_namespace,
        )


_START = "<!-- pq-volunteer-pool-attribution:start -->"
_HEADING = "## Volunteer Compute Pool Attribution"
_END = "<!-- pq-volunteer-pool-attribution:end -->"


def render_model_card_pool_attribution(attr: VolunteerPoolAttribution) -> str:
    hardware = ", ".join(f"`{name}` ({n})" for name, n in attr.participating_hardware_classes.items())
    return "\n".join((
        _START, _HEADING, "",
        "The PrismaQuant volunteer compute pool contributed to this release.", "",
        f"- Campaign `{attr.campaign_id}`",
        f"- Publisher `{attr.publisher_hf_namespace}`",
        f"- Verified units {attr.verified_unit_count} of {attr.total_unit_count}",
        f"- Participating hardware classes {hardware or 'none'}",
        f"- Unique pseudonymous contributors {attr.unique_pseudonymous_contributors}",
        f"- Acceptance mode `{attr.acceptance_mode}`",
        f"- Provenance Merkle root `{attr.provenance_merkle_root}`",
        f"- [Receipt archive]({attr.receipt_archive_ref})", _END,
    ))


def validate_model_card_pool_attribution(readme_text: str, expected: VolunteerPoolAttribution) -> None:
    _require(readme_text.count(_START) == readme_text.count(_HEADING) == readme_text.count(_END) == 1
             and f"\n{render_model_card_pool_attribution(expected)}\n" in f"\n{readme_text}\n",
             "missing or inconsistent volunteer attribution")


def federated_evidence_slot(record, *, card=None) -> ShipcardFederatedEvidenceSlot:
    """Read the closed v1 payload. The card owns the surrounding record."""
    if not isinstance(record, Mapping) or record.get("slot") != SHIPCARD_FEDERATED_SLOT_NAME:
        raise ValueError("missing federated_provenance record")
    if record.get("passed") is not True:
        raise ValueError("federated evidence failed")
    try:
        evidence = ShipcardFederatedEvidenceSlot(**record.get("metrics"))
    except TypeError as exc:
        raise ValueError("invalid federated_provenance fields") from exc
    if card is not None:
        if not card.get("model_sha") or record.get("model_sha") != card["model_sha"]:
            raise ValueError("federated evidence belongs to another build")
        build = card.get("build")
        if (not isinstance(build, Mapping)
                or build.get("trusted_pool_manifest_sha256") != evidence.trusted_pool_manifest_sha256):
            raise ValueError("missing or inconsistent trusted pool manifest in the build")
    return evidence


def pool_attribution(attribution=None, *, evidence=None, total_unit_count=None):
    """Bind the public summary to the evidence and the declared population."""
    if isinstance(attribution, ShipcardFederatedEvidenceSlot):
        _require(evidence is None, "duplicate pool evidence")
        evidence, attribution = attribution, None
    if isinstance(attribution, Mapping):
        attribution = VolunteerPoolAttribution(**attribution)
    _require(attribution is None or isinstance(attribution, VolunteerPoolAttribution), "invalid pool attribution")
    if evidence is not None:
        if isinstance(evidence, Mapping):
            evidence = ShipcardFederatedEvidenceSlot(**evidence)
        _require(isinstance(evidence, ShipcardFederatedEvidenceSlot), "invalid pool evidence")
        _check.integer(total_unit_count, where="total_unit_count", minimum=evidence.verified_leaf_count)
        expected = VolunteerPoolAttribution.from_shipcard_slot(evidence, total_unit_count=total_unit_count)
        _require(attribution in (None, expected), "pool attribution differs from shipcard")
        return expected
    return attribution


def catalog_pool_attribution(document):
    return pool_attribution(document.get("volunteer_pool_attribution"),
                            evidence=document.get(SHIPCARD_FEDERATED_SLOT_NAME),
                            total_unit_count=document.get("total_unit_count"))


def shipcard_pool_attribution(card, expected=None):
    """Compare the release plan, build and shipcard evidence before checking the model card."""
    build = card["build"]
    declared = pool_attribution(build.get("volunteer_pool_attribution"))
    _require(expected is None or declared in (None, expected), "pool attribution differs from build")
    slots = card["slots"]
    if expected or declared or "trusted_pool_manifest_sha256" in build:
        _require(SHIPCARD_FEDERATED_SLOT_NAME in slots, "missing federated evidence")
    evidence = (federated_evidence_slot(slots[SHIPCARD_FEDERATED_SLOT_NAME], card=card)
                if SHIPCARD_FEDERATED_SLOT_NAME in slots else None)
    return pool_attribution(expected or declared, evidence=evidence, total_unit_count=build.get("total_unit_count"))


def _relative_path(path: str) -> None:
    _check.string(path, where="path")
    _require("\\" not in path and not {"", ".", ".."}.intersection(path.split("/")),
             "requires a normalized relative file path")


@dataclass(frozen=True)
class PublishedFileEntry:
    path: str
    byte_size: int
    sha256: str

    def __post_init__(self) -> None:
        _relative_path(self.path)
        _check.integer(self.byte_size, where="byte_size", minimum=0)
        _check.sha256(self.sha256, where="sha256")


@dataclass(frozen=True)
class RevisionPublicationReceipt:
    repo_id: str
    revision: str
    parent_commit: str
    result_commit: str
    file_inventory: tuple[PublishedFileEntry, ...]
    gate_verdict: str
    shipcard_sha256: str | None

    def __post_init__(self) -> None:
        _check.string(self.repo_id, where="repo_id")
        namespace, _, repo = self.repo_id.partition("/")
        _check.string(namespace, where="namespace", pattern=_namespace)
        _check.string(repo, where="repository", pattern=_token)
        _check.string(self.revision, where="revision")
        _check.string(self.parent_commit, where="parent_commit", pattern=_commit)
        _check.string(self.result_commit, where="result_commit", pattern=_commit)
        _require(self.gate_verdict == "PASS", "publication gate did not pass")
        _require(type(self.file_inventory) is tuple and self.file_inventory
                 and all(type(f) is PublishedFileEntry for f in self.file_inventory), "invalid inventory")
        files = {f.path: f.sha256 for f in self.file_inventory}
        _require(len(files) == len(self.file_inventory), "duplicate published file")
        if self.revision != "catalog":
            _check.sha256(self.shipcard_sha256, where="shipcard_sha256")
        _require(files.get("shipcard.json") == self.shipcard_sha256, "shipcard digest mismatch")

    @property
    def observation_key(self) -> tuple[str, str, str]:
        return self.repo_id, self.revision, self.result_commit


@dataclass(frozen=True)
class CampaignPublicationReceipt:
    campaign_id: str
    publisher_hf_namespace: str
    revisions: tuple[RevisionPublicationReceipt, ...]
    allow_unverified: bool = False

    def __post_init__(self) -> None:
        _require(self.allow_unverified is False, "automated publication cannot allow_unverified")
        _check.string(self.campaign_id, where="campaign_id", pattern=_token)
        _check.string(self.publisher_hf_namespace, where="publisher_hf_namespace", pattern=_namespace)
        _require(type(self.revisions) is tuple and self.revisions
                 and all(type(r) is RevisionPublicationReceipt for r in self.revisions), "invalid revisions")
        _require(all(r.repo_id.split("/")[0] == self.publisher_hf_namespace for r in self.revisions),
                 "wrong publisher namespace")
        _require(len({(r.repo_id, r.revision) for r in self.revisions}) == len(self.revisions),
                 "duplicate publication revision")


@dataclass(frozen=True)
class RemoteFileObservation:
    path: str
    byte_size: int
    lfs_sha256_or_none: str | None
    streamed_sha256_or_none: str | None

    def __post_init__(self) -> None:
        _relative_path(self.path)
        _check.integer(self.byte_size, where="byte_size", minimum=0)
        for digest in (self.lfs_sha256_or_none, self.streamed_sha256_or_none):
            if digest is not None:
                _check.sha256(digest, where="remote digest")


def verify_remote_publication_receipt(
    receipt: CampaignPublicationReceipt,
    remote_observations_by_revision: Mapping[tuple[str, str, str], Iterable[RemoteFileObservation]],
    *, expected_revisions: Iterable[tuple[str, str]],
) -> None:
    """Match the sealed release plan, then verify all files at each recorded commit."""
    _require(type(receipt) is CampaignPublicationReceipt, "invalid publication receipt")
    planned = set()
    for pair in expected_revisions:
        _require(type(pair) is tuple and len(pair) == 2, "invalid release plan revision")
        _check.string(pair[0], where="repo_id")
        _check.string(pair[1], where="revision")
        _require(pair not in planned, "duplicate release plan revision")
        planned.add(pair)
    _require(planned and planned == {(r.repo_id, r.revision) for r in receipt.revisions},
             "receipt revisions differ from the sealed release plan")
    remote = remote_observations_by_revision
    _require(remote.keys() == {r.observation_key for r in receipt.revisions}, "remote revisions differ")
    for revision in receipt.revisions:
        missing = {f.path: f for f in revision.file_inventory}
        for observed in remote[revision.observation_key]:
            _require(type(observed) is RemoteFileObservation, "invalid remote observation")
            expected = missing.pop(observed.path, None)
            label = f"{revision.revision}/{observed.path}"
            if expected is None:
                _check.fail(f"extra or repeated remote file {label}")
            _require(observed.byte_size == expected.byte_size, f"wrong byte size for {label}")
            hashes = {observed.lfs_sha256_or_none, observed.streamed_sha256_or_none} - {None}
            _require(hashes == {expected.sha256}, f"missing or incorrect digest for {label}")
        _require(not missing, f"missing remote files for {revision.revision}: {sorted(missing)}")


class CampaignLifecycleState(StrEnum):
    STAGED = "STAGED"
    INGESTED = "INGESTED"
    VERIFIED = "VERIFIED"
    ACCEPTED = "ACCEPTED"
    SEALED = "SEALED"
    RELEASE_VERIFIED = "RELEASE_VERIFIED"
    PUBLISHED = "PUBLISHED"
    REMOTE_VERIFIED = "REMOTE_VERIFIED"
    PRUNE_PENDING = "PRUNE_PENDING"
    PRUNED = "PRUNED"
    HOLD_OPERATOR_AUDIT = "HOLD_OPERATOR_AUDIT"
    PAUSED_STALE = "PAUSED_STALE"


_State = CampaignLifecycleState
_linear = tuple(state for state in _State if state not in (_State.HOLD_OPERATOR_AUDIT, _State.PAUSED_STALE))
_successor = dict(pairwise(_linear))


def validate_lifecycle_transition(
    current: CampaignLifecycleState, target: CampaignLifecycleState, *,
    publish_outcome_unknown: bool = False,
) -> None:
    """Validate automatic steps. An operator must reconcile a hold or restore the saved pre-pause state."""
    current, target = _State(current), _State(target)
    _require(type(publish_outcome_unknown) is bool, "invalid publish outcome")
    if publish_outcome_unknown:
        _require(target == _State.HOLD_OPERATOR_AUDIT, "unknown publication requires operator audit")
    if current == target or _successor.get(current) == target:
        return
    if target == _State.HOLD_OPERATOR_AUDIT and current in (_State.RELEASE_VERIFIED, _State.PUBLISHED):
        return
    if target == _State.PAUSED_STALE and current in _linear[:_linear.index(_State.PUBLISHED)]:
        return
    _check.fail(f"invalid lifecycle transition {current} -> {target}")


@dataclass(frozen=True)
class PruneCandidateFile:
    path: str
    owner_campaign_id: str
    created_or_downloaded_by_campaign: bool
    cross_campaign_refcount: int
    is_receipt_archive: bool

    def __post_init__(self) -> None:
        _relative_path(self.path)
        _check.string(self.owner_campaign_id, where="owner_campaign_id", pattern=_token)
        _check.integer(self.cross_campaign_refcount, where="cross_campaign_refcount", minimum=0)
        _require(type(self.created_or_downloaded_by_campaign) is bool
                 and type(self.is_receipt_archive) is bool, "invalid prune flags")


@dataclass(frozen=True)
class DurablePruneManifest:
    campaign_id: str
    grace_snapshot_name: str
    grace_days: int
    paths: tuple[str, ...]

    def __post_init__(self) -> None:
        _check.string(self.campaign_id, where="campaign_id", pattern=_token)
        name = _check.string(self.grace_snapshot_name, where="grace_snapshot_name", pattern=_snapshot)
        _require(".." not in name, "invalid grace_snapshot_name")
        _relative_path(name.partition("@")[0])
        _check.integer(self.grace_days, where="grace_days", minimum=1)
        _require(type(self.paths) is tuple, "prune paths must be a tuple")
        for path in self.paths:
            _relative_path(path)
        _require(len(set(self.paths)) == len(self.paths), "duplicate prune path")


def build_durable_prune_manifest(
    campaign_id: str, lifecycle_state: CampaignLifecycleState, candidates: Iterable[PruneCandidateFile],
    grace_snapshot_name: str, grace_days: int = 7,
) -> DurablePruneManifest:
    """Plan relative paths only. Persist the plan and create the ZFS snapshot before unlinking."""
    _require(_State(lifecycle_state) in (_State.REMOTE_VERIFIED, _State.PRUNE_PENDING),
             "prune requires remote verification")
    paths = []
    seen = set()
    for candidate in candidates:
        _require(type(candidate) is PruneCandidateFile, "invalid prune candidate")
        _require(candidate.path not in seen, "duplicate prune path")
        seen.add(candidate.path)
        if (candidate.owner_campaign_id == campaign_id and candidate.created_or_downloaded_by_campaign
                and candidate.cross_campaign_refcount == 0 and not candidate.is_receipt_archive):
            paths.append(candidate.path)
    return DurablePruneManifest(campaign_id, grace_snapshot_name, grace_days, tuple(sorted(paths)))
