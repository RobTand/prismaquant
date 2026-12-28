"""Release contracts. One CPU and 256 MiB per worker. All observations use local fixtures."""
from dataclasses import replace
import json

import pytest

from prismaquant import federated_release_contracts as release
from prismaquant.digests import bytes_sha256digest
from prismaquant.federated_release_contracts import CampaignLifecycleState as State

WIRE = "a" * 64
RECEIPT = "b" * 64
ROOT = "c" * 64
ARCHIVE = "https://example.org/receipts/v1.jsonl"
CLASSES = {"sm_121a": 2, "gfx1201": 1}
SNAPSHOT = "storage_pool/pq-campaigns@grace-pilot"
PLAN = tuple(("team/model", branch) for branch in ("a16", "blackwell", "main", "catalog"))


def _leaf(i):
    return release.MerkleLeafInput("verified_by_server", f"cell-{i}", WIRE, RECEIPT, "A", 100 + i)


def test_merkle_bytes_and_unpadded_three_leaf_tree():
    leaves = [_leaf(i) for i in range(3)]
    digests = [
        bytes_sha256digest(b"pq.fed.merkle.leaf.v1\0" + (
            f'{{"acceptance_mode":"A","cell_id":"cell-{i}","evidence_layer":"verified_by_server",'
            f'"server_receipt_sha256":"{RECEIPT}","trusted_wire_sha256":"{WIRE}","verified_utc_s":{100+i}}}'
        ).encode())
        for i in range(3)
    ]
    domain = b"pq.fed.merkle.node.v1\0"
    pair = bytes_sha256digest(domain + bytes(7) + b"\x02" + digests[0] + digests[1])
    expected = bytes_sha256digest(domain + bytes(7) + b"\x03" + pair + digests[2])
    assert release.build_provenance_merkle_tree(leaves) == expected.hex()
    assert release.build_inclusion_proof(leaves, 2).siblings == (pair.hex(),)
    assert release.build_provenance_merkle_tree(leaves[::-1]) != expected.hex()
    with pytest.raises(ValueError, match="duplicate cell"):
        release.build_provenance_merkle_tree([*leaves, leaves[-1]])
    with pytest.raises(ValueError, match="empty"):
        release.build_provenance_merkle_tree([])


@pytest.mark.parametrize("size", [1, 2, 3, 5, 8, 13])
def test_each_leaf_has_one_position_and_proof_shape(size):
    leaves = tuple(map(_leaf, range(size)))
    root = release.build_provenance_merkle_tree(leaves)
    assert root == release.build_provenance_merkle_tree(list(leaves))
    for index, leaf in enumerate(leaves):
        proof = release.build_inclusion_proof(leaves, index)
        verify = release.verify_inclusion_proof
        assert verify(leaf, proof, root)
        assert not verify(leaf, proof, WIRE)
        assert not verify(replace(leaf, trusted_wire_sha256=ROOT), proof, root)
        assert not verify(leaf, replace(proof, index=index + 1), root)
        assert not verify(leaf, replace(proof, leaf_count=size + 1), root)
        assert not verify(leaf, replace(proof, siblings=(*proof.siblings, ROOT)), root)
        if proof.siblings:
            assert not verify(leaf, replace(proof, siblings=(WIRE, *proof.siblings[1:])), root)
            assert not verify(leaf, replace(proof, siblings=proof.siblings[:-1]), root)
    for invalid in (-1, size, True):
        with pytest.raises(ValueError):
            release.build_inclusion_proof(leaves, invalid)


@pytest.mark.parametrize("layer", ["claimed_by_worker", "worker_reported_runtime", "", "signed"])
def test_only_layer_four_can_be_sealed(layer):
    with pytest.raises(ValueError, match="verified_by_server"):
        replace(_leaf(0), evidence_layer=layer)


def _slot(classes=CLASSES):
    return release.ShipcardFederatedEvidenceSlot(
        1, "pilot", "A", ROOT, 3, WIRE, RECEIPT, 12_000_000, ARCHIVE, WIRE, classes, "team",
        unique_pseudonymous_contributors=2,
    )


def test_slot_wire_size_and_card_budget_are_inclusive():
    assert release.SHIPCARD_FEDERATED_SLOT_NAME == "federated_provenance"
    classes = CLASSES.copy()
    slot = _slot(classes)
    classes.clear()
    assert json.loads(slot.encoded()) == slot.to_dict()
    assert slot.to_dict()["unique_pseudonymous_contributors"] == 2
    assert slot.hardware_class_summary == CLASSES
    exact = replace(slot, receipt_archive_uri=ARCHIVE + "a" * (8192 - len(slot.encoded())))
    assert len(exact.encoded()) == 8192
    with pytest.raises(ValueError, match="slot_bytes"):
        replace(exact, receipt_archive_uri=exact.receipt_archive_uri + "x")
    release.check_shipcard_total_budget(262144 - 8192, 8192)
    for args in [(262144 - 8191, 8192), (0, 8193), (-1, 1), (0, True)]:
        with pytest.raises(ValueError):
            release.check_shipcard_total_budget(*args)
    for change in (dict(schema_version=2), dict(verified_leaf_count=4), dict(policy_digest_sha256="x")):
        with pytest.raises(ValueError):
            replace(slot, **change)


def test_slot_contributors_cannot_exceed_verified_units():
    for count in (0, 3):
        slot = replace(_slot(), unique_pseudonymous_contributors=count)
        assert json.loads(slot.encoded())["unique_pseudonymous_contributors"] == count
    for count in (-1, 4, True):
        with pytest.raises(ValueError, match="contributors"):
            replace(_slot(), unique_pseudonymous_contributors=count)


def test_license_replaces_all_legacy_fields_including_credit_and_contact():
    template = """Author: Robert Tand
Contact: robert.tand@icloud.com
Original Repository: https://huggingface.co/rdtand/<repository>
Copyright (c) 2026 Robert Tand
> Quantized with PrismaQuant by Robert Tand —
> https://huggingface.co/rdtand/<repository>"""
    default = release.PublisherIdentityConfig.default_rdtand()
    assert (default.hf_namespace, default.licensor_name) == ("rdtand", "Robert Tand")
    assert release.render_weights_license_header(template, default) == template
    publisher = release.PublisherIdentityConfig("team", "A Leader", "Team", "https://example.org")
    text = release.render_weights_license_header(template, publisher)
    assert text.count("A Leader") == 3 and text.count("huggingface.co/team/") == 2
    assert publisher.contact_url in text
    assert not any(old in text for old in ("Robert Tand", "rdtand", "icloud.com"))
    release.validate_weights_license_header(text, template, publisher)
    repo = "Qwen4-35B-PQX"
    concrete = text.replace("<repository>", repo)
    assert release.render_weights_license_header(template, publisher, repository=repo) == concrete
    release.validate_weights_license_header(concrete, template, publisher, repository=repo)
    with pytest.raises(ValueError):
        release.validate_weights_license_header(concrete, template, publisher, repository="other")
    for bad in (template, text + " Robert Tand", text.replace("team/", "rdtand/", 1)):
        with pytest.raises(ValueError):
            release.validate_weights_license_header(bad, template, publisher)
    with pytest.raises(ValueError):
        replace(publisher, hf_namespace="team/other")
    with pytest.raises(ValueError, match="stale"):
        release.render_weights_license_header(template, replace(default, hf_namespace="team"))


def test_parameterized_license_template():
    template = ("<organization_display_name> / <licensor_name> / <contact_url> / "
                "https://huggingface.co/<hf_namespace>/<repository>")
    publisher = release.PublisherIdentityConfig("team", "A Leader", "Team", "https://example.org")
    assert release.render_weights_license_header(template, publisher) == (
        "Team / A Leader / https://example.org / https://huggingface.co/team/<repository>"
    )
    tandy = replace(publisher, licensor_name="Robert Tandy")
    assert "Robert Tandy /" in release.render_weights_license_header(template, tandy)


def _attribution():
    return release.VolunteerPoolAttribution("pilot", 3, 5, CLASSES, 2, ROOT, ARCHIVE, "A", "team")


def test_model_card_attribution_matches_serialized_shipcard():
    slot = release.ShipcardFederatedEvidenceSlot(**json.loads(_slot().encoded()))
    from_slot = release.VolunteerPoolAttribution.from_shipcard_slot
    attr = from_slot(slot, total_unit_count=5)
    assert attr == _attribution()
    block = release.render_model_card_pool_attribution(attr)
    assert "Unique pseudonymous contributors 2" in block
    release.validate_model_card_pool_attribution(block, attr)
    changed = replace(slot, unique_pseudonymous_contributors=1)
    with pytest.raises(ValueError, match="attribution"):
        release.validate_model_card_pool_attribution(block, from_slot(changed, total_unit_count=5))
    with pytest.raises(ValueError, match="total_unit_count"):
        from_slot(slot, total_unit_count=2)


def test_markdown_requires_one_exact_aggregate_block():
    attr = _attribution()
    block = release.render_model_card_pool_attribution(attr)
    assert block.startswith("<!-- pq-volunteer-pool-attribution:start -->")
    assert block.endswith("<!-- pq-volunteer-pool-attribution:end -->")
    assert block.index("gfx1201") < block.index("sm_121a")
    readme = (f"# Model\n\n{block}\n\n## Use\nContainer: registry/pqx@sha256:{WIRE}\n"
              "vLLM 0.14.1.2 uses aten::add_, std::array and cuda::.\n"
              "## License\nContact: robert.tand@icloud.com\n")
    validate = release.validate_model_card_pool_attribution
    validate(readme, attr)
    for bad in ("", block + "\n" + block, block.replace(ROOT, WIRE), block.replace("3 of 5", "4 of 5"),
                block.replace("sm_121a", "sm_120"), block.replace(ARCHIVE, "fake"),
                readme + "\n## Volunteer Compute Pool Attribution\nVerified units 5 of 5\n"):
        with pytest.raises(ValueError):
            validate(bad, attr)


@pytest.mark.parametrize("change", [
    dict(verified_unit_count=4), dict(total_unit_count=2), dict(unique_pseudonymous_contributors=True),
    dict(participating_hardware_classes={"user@example.org": 3}), dict(campaign_id="192.0.2.1"),
    dict(receipt_archive_ref="https://example.org/worker@example.org"),
    dict(receipt_archive_ref="https://[2001:db8::1]/receipts"), dict(campaign_id="::1"),
    dict(participating_hardware_classes={"2001:db8:0:0:0:0:0:1": 3}),
])
def test_bad_public_aggregates_never_render(change):
    with pytest.raises(ValueError):
        replace(_attribution(), **change)


@pytest.fixture
def publication():
    weights = release.PublishedFileEntry("weights/model.safetensors", 1024, WIRE)
    card = release.PublishedFileEntry("shipcard.json", 262144, ROOT)
    index = release.PublishedFileEntry("index.json", 90, RECEIPT)
    revisions = tuple(
        release.RevisionPublicationReceipt(
            repo_id, branch, "0" * 40, str(i) * 40,
            (index,) if branch == "catalog" else (weights, card), "PASS",
            None if branch == "catalog" else ROOT,
        )
        for i, (repo_id, branch) in enumerate(PLAN, 1)
    )
    receipt = release.CampaignPublicationReceipt("pilot", "team", revisions)
    remote = {
        revision.observation_key: [
            release.RemoteFileObservation(f.path, f.byte_size, WIRE, None) if f == weights
            else release.RemoteFileObservation(f.path, f.byte_size, None, f.sha256)
            for f in reversed(revision.file_inventory)
        ] for revision in revisions
    }
    return receipt, remote


def test_all_revisions_require_an_exact_commit_and_file_set(publication):
    receipt, remote = publication
    verify = release.verify_remote_publication_receipt
    assert receipt.revisions[-1].observation_key == ("team/model", "catalog", "4" * 40)
    verify(receipt, remote, expected_revisions=reversed(PLAN))
    for key, files in remote.items():
        others = remote.copy()
        del others[key]
        extra = replace(files[0], path="unexpected")
        for bad in (others, {**others, (*key[:2], "f" * 40): files},
                    {**remote, ("team/model", "extra", "f" * 40): files},
                    {**remote, key: files[1:]}, {**remote, key: [*files, extra]},
                    {**remote, key: [*files, files[0]]}):
            with pytest.raises(ValueError):
                verify(receipt, bad, expected_revisions=PLAN)


@pytest.mark.parametrize("omitted", ["a16", "blackwell", "main", "catalog"])
def test_partial_publication_cannot_confirm_itself(publication, omitted):
    receipt, remote = publication
    revisions = tuple(r for r in receipt.revisions if r.revision != omitted)
    partial = replace(receipt, revisions=revisions)
    observed = {r.observation_key: remote[r.observation_key] for r in revisions}
    with pytest.raises(ValueError, match="sealed release plan"):
        release.verify_remote_publication_receipt(partial, observed, expected_revisions=PLAN)


@pytest.mark.parametrize("plan", [
    (), (*PLAN, PLAN[0]), PLAN[:-1], (("team/other", "a16"), *PLAN[1:]),
    (*PLAN, ("", "main")), (*PLAN, ("team/model", "")), (*PLAN, ("team/model",)),
])
def test_release_plan_requires_unique_exact_revision_pairs(publication, plan):
    receipt, remote = publication
    with pytest.raises(ValueError):
        release.verify_remote_publication_receipt(receipt, remote, expected_revisions=plan)


@pytest.mark.parametrize("change", [
    dict(byte_size=1025), dict(lfs_sha256_or_none=ROOT), dict(lfs_sha256_or_none=None),
    dict(lfs_sha256_or_none=None, streamed_sha256_or_none=ROOT),
    dict(streamed_sha256_or_none=ROOT), dict(lfs_sha256_or_none=ROOT, streamed_sha256_or_none=WIRE),
])
def test_remote_requires_size_and_every_available_hash(publication, change):
    receipt, remote = publication
    files = remote[receipt.revisions[0].observation_key]
    files[-1] = replace(files[-1], **change)
    with pytest.raises(ValueError):
        release.verify_remote_publication_receipt(receipt, remote, expected_revisions=PLAN)


def test_no_unverified_or_ambiguous_receipt(publication):
    receipt, _ = publication
    tier = receipt.revisions[0]
    for change in (dict(allow_unverified=True), dict(allow_unverified=0), dict(revisions=()),
                   dict(revisions=(tier, tier)), dict(publisher_hf_namespace="another")):
        with pytest.raises(ValueError):
            replace(receipt, **change)
    for change in (dict(parent_commit="main"), dict(result_commit="HEAD"), dict(gate_verdict="FAIL"),
                   dict(shipcard_sha256=WIRE), dict(file_inventory=tier.file_inventory * 2)):
        with pytest.raises(ValueError):
            replace(tier, **change)


def test_linear_progress_and_crash_replay():
    states = [State(name) for name in (
        "STAGED INGESTED VERIFIED ACCEPTED SEALED RELEASE_VERIFIED PUBLISHED REMOTE_VERIFIED "
        "PRUNE_PENDING PRUNED"
    ).split()]
    for state in State:
        release.validate_lifecycle_transition(state, state)
    for i, current in enumerate(states):
        for j, target in enumerate(states):
            if j in (i, i + 1):
                release.validate_lifecycle_transition(current, target)
            else:
                with pytest.raises(ValueError):
                    release.validate_lifecycle_transition(current, target)


def test_unknown_outcome_and_stale_pause_cannot_advance_to_prune():
    validate = release.validate_lifecycle_transition
    for state in (State.RELEASE_VERIFIED, State.PUBLISHED):
        validate(state, State.HOLD_OPERATOR_AUDIT, publish_outcome_unknown=True)
        with pytest.raises(ValueError):
            validate(state, State.PUBLISHED, publish_outcome_unknown=True)
    validate(State.ACCEPTED, State.PAUSED_STALE)
    for state in (State.PAUSED_STALE, State.HOLD_OPERATOR_AUDIT):
        for target in (State.PUBLISHED, State.REMOTE_VERIFIED, State.PRUNE_PENDING, State.PRUNED):
            with pytest.raises(ValueError):
                validate(state, target)


def test_prune_replays_only_owned_unshared_non_archive_files():
    owned = release.PruneCandidateFile("weights/model", "pilot", True, 0, False)
    candidates = [
        owned, replace(owned, path="scratch"),
        replace(owned, path="other", owner_campaign_id="another"),
        replace(owned, path="shared", cross_campaign_refcount=1),
        replace(owned, path="borrowed", created_or_downloaded_by_campaign=False),
        replace(owned, path="receipts", is_receipt_archive=True),
    ]
    build = release.build_durable_prune_manifest
    plan = build("pilot", State.REMOTE_VERIFIED, candidates, SNAPSHOT)
    assert plan.paths == ("scratch", "weights/model") and plan.grace_days == 7
    assert plan == build("pilot", State.PRUNE_PENDING, reversed(candidates), SNAPSHOT)
    for state in set(State) - {State.REMOTE_VERIFIED, State.PRUNE_PENDING}:
        with pytest.raises(ValueError):
            build("pilot", state, candidates, SNAPSHOT)
    for name, days in (("", 7), ("  ", 7), (SNAPSHOT, 0), (SNAPSHOT, True)):
        with pytest.raises(ValueError):
            build("pilot", State.REMOTE_VERIFIED, candidates, name, days)
    with pytest.raises(ValueError, match="duplicate"):
        build("pilot", State.REMOTE_VERIFIED, [owned, replace(owned, is_receipt_archive=True)], SNAPSHOT)
    for change in (dict(path="../other"), dict(path="/outside"), dict(cross_campaign_refcount=False),
                   dict(is_receipt_archive=0), dict(created_or_downloaded_by_campaign=1)):
        with pytest.raises(ValueError):
            replace(owned, **change)


@pytest.mark.parametrize("change", [
    dict(campaign_id="../pilot"), dict(grace_days=0), dict(grace_days=True),
    dict(grace_snapshot_name="snap"), dict(grace_snapshot_name=""),
    dict(grace_snapshot_name="pool//data@snap"), dict(grace_snapshot_name="pool/data/@snap"),
    dict(grace_snapshot_name="pool/../data@snap"), dict(grace_snapshot_name="pool/data@snap..x"),
    dict(paths=("../escape",)), dict(paths=("/etc/passwd",)), dict(paths=("a/./b",)),
    dict(paths=("scratch", "scratch")), dict(paths=["scratch"]),
])
def test_reloaded_prune_manifest_validates_all_fields(change):
    saved = dict(campaign_id="pilot", grace_snapshot_name=SNAPSHOT, grace_days=1, paths=("scratch",))
    with pytest.raises(ValueError):
        release.DurablePruneManifest(**(saved | change))
