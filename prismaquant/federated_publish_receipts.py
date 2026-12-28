"""Remote verification and JSON serialization for automated campaign publication receipts."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict

from .contract_checks import strict_json_loads
from .digests import DIRECT_ASCII_STRICT as codec, IncrementalSha256
from .federated_release_contracts import (
    CampaignPublicationReceipt, PublishedFileEntry, RemoteFileObservation, RevisionPublicationReceipt,
    verify_remote_publication_receipt,
)

PublishedArtifactReceipt = CampaignPublicationReceipt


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
