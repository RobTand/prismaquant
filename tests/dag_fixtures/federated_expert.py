"""Shared public campaign, signed input and staging fixtures."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from prismaquant import dag_federated_protocol as wire
from prismaquant.dag_federated_r2_meter import R2MeteredTokenMint
from prismaquant.digests import bytes_sha256hex


CONTROLLER = bytes(range(32))
MINT = R2MeteredTokenMint(CONTROLLER)
NOW = 1800000000


@pytest.fixture
def golden():
    return wire.loads(Path(__file__).with_name("dag_federated_v2_golden.json").read_bytes())


@pytest.fixture
def prepare(tmp_path, expert):
    from prismaquant.dag_federated_prep import WEIGHT_ROLES, public_metadata, stage_sidecars

    _, inputs, numeric, data, _ = expert

    def pin(raw):
        path = tmp_path / bytes_sha256hex(raw)
        path.write_bytes(raw)
        return dict(path=str(path), sha256=path.name)

    def prepared(manifest, cell=None, *, store=None):
        doc = replace(inputs, cell_id=cell or manifest.cell_id)
        work = replace(manifest, cell_id=doc.cell_id, input_manifest_sha256=doc.sha256).signed(CONTROLLER)
        pins = dict(input_manifest=pin(doc.canonical_bytes()), numeric_contract=pin(numeric))
        pins.update({role: pin(raw) for role, raw in data.items() if role not in WEIGHT_ROLES})
        _, keys, _ = public_metadata(work, pins, 256 << 20)
        if store is not None:
            stage_sidecars(store, MINT, doc, keys, pins, NOW + 600)
        return dict(manifest=work, publication=pins, sidecar_keys=keys)

    return prepared


@pytest.fixture
def approved_campaign(tmp_path, golden, expert):
    from prismaquant.campaign_registry import CampaignRegistry

    manifest = expert[0]
    binding = manifest.binding
    publisher = wire.CampaignPublisherSpec("Open Lab", binding.campaign_leader_id, binding.public_target_hf_repo,
                                           binding.upstream_open_license, binding.publisher_hf_namespace)
    inventory = [dict(path="config.json")]
    inventory.extend(dict(path=w["filename"], size=w["byte_size"], lfs=dict(oid=w["lfs_sha256"]))
                     for w in golden["source"]["weight_files"])
    release = wire.ReleaseIdentity(manifest.computation.sha256, 2.5, ("sm120",), *["a" * 64] * 3)
    with closing(CampaignRegistry(tmp_path / "campaign.db", publisher=publisher)) as registry:
        proposal = registry.propose(repo_id=binding.public_source_hf_repo, source_commit_sha=binding.source_commit_sha,
            gated=False, source_public=True, target_public=True, upstream_open_license=binding.upstream_open_license,
            redistribution_approved=True, calibration_disclosure_approved=True, file_inventory=inventory,
            json_contents_by_path={"config.json": dict(model_type="qwen4_moe")},
            computation=manifest.computation, releases=[release])
        registry.approve(proposal.campaign_id, operator_id="operator")
        yield registry, replace(manifest, binding=proposal.binding).signed(CONTROLLER)


@pytest.fixture
def public_config(approved_campaign, golden, tmp_path):
    registry, _ = approved_campaign
    root = tmp_path / "storage_pool/pq-campaigns"
    root.mkdir(parents=True)
    return dict(keys={wire.TrustClass.PUBLIC_VOLUNTEER: CONTROLLER}, workers=[],
                project_url=golden["boinc_offer"]["boinc_project_url"], object_root=root, campaign_registry=registry)
