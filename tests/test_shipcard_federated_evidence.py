"""CPU only. Each worker needs one CPU and less than 256 MiB."""

from dataclasses import replace
import hashlib
import json

import pytest

from prismaquant import dag_federated_protocol as wire, federated_release_contracts as release
from prismaquant import shipcard, shipcard_slots


SLOT = release.SHIPCARD_FEDERATED_SLOT_NAME
SEED = bytes(range(32))
POOL = "f" * 64
RATE = "URTQ1_KA2_MAAAA"
RUNTIME = wire.SoftwareProvenanceRef("a" * 64, "https://issuer.example.org", "builder", "b" * 64, 1, "1.0.0")
REPLAY = dict(verifier_public_key=wire.ed25519_public_key(SEED), expected_trusted_pool_manifest_sha256=POOL)


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.setenv("PQ_SHIPCARD_RS_THREADS", "1")
    root = tmp_path / "export"
    root.mkdir()
    (root / "config.json").write_text('{"model_type":"fixture"}')
    (root / "model.safetensors").write_bytes(b"weights")
    card = shipcard.open_shipcard(root, build={"trusted_pool_manifest_sha256": POOL})
    assert SLOT in shipcard.unfilled_slots(card)
    return root / "shipcard.json", tmp_path / "receipts.v1.jsonl"


@pytest.fixture
def selection():
    return {role: dict(manifest_sha256="1" * 64, cell_id="expert", leaf_id=role, role=role,
                       rate_label=RATE, wire_sha256=digit * 64)
            for role, digit in zip(("w1", "w3", "w2"), "234", strict=True)}


@pytest.fixture
def receipts(selection):
    return [wire.ServerVerifiedReceipt(
        **pins, worker_claim_sha256=None if role == "w2" else "5" * 64,
        verified_utc_s=1700000000, full_gram_distortion=0.125, fp64_row_collapse_guard_passed=True,
        verification_mode="TRUSTED_FALLBACK_ENCODE" if role == "w2" else "MODE_A_TRUSTED_REENCODE",
        trusted_producer_runtime=RUNTIME,
    ).signed(SEED) for role, pins in selection.items()]


def seal(paths, receipts, selection, **overrides):
    options = dict(verifier_public_key=REPLAY["verifier_public_key"], trusted_leaves=selection,
                   trusted_pool_manifest_sha256=POOL, policy_digest_sha256="6" * 64, campaign_id="pilot",
                   publisher_hf_namespace="research-team", receipt_archive_uri="hf://team/receipts.v1.jsonl",
                   hardware_class_summary={"sm120": 2, "sm121": 1}, unique_pseudonymous_contributors=1)
    return shipcard.write_federated_receipt_archive(*paths, iter(receipts), **(options | overrides))


def replay(paths, selection, **overrides):
    return shipcard.verify_shipcard_federated_evidence(*paths, trusted_leaves=selection, **(REPLAY | overrides))


@pytest.fixture
def sealed(paths, receipts, selection):
    return seal(paths, receipts, selection)


def test_seal_replay_and_inclusion(paths, sealed, receipts, selection):
    path, archive = paths
    card = shipcard.load_shipcard(path)
    assert path.stat().st_size == shipcard.SHIPCARD_RESERVED_BYTES
    assert b"signature" not in path.read_bytes()
    assert card["slots"][SLOT]["metrics"] == sealed.to_dict()
    assert len(sealed.encoded()) <= 8192
    assert shipcard.verify(card, model_dir=path.parent, required=[SLOT]) == []
    raw = archive.read_bytes()
    assert sealed.receipt_archive_byte_size == len(raw)
    assert sealed.receipt_archive_sha256 == hashlib.sha256(raw).hexdigest()
    header, *entries = map(json.loads, raw.splitlines())
    assert header["schema"] == "prismaquant.federated_receipt_archive/1"
    assert [wire.ServerVerifiedReceipt.parse(row["receipt"]) for row in entries] == receipts
    leaves = shipcard.verify_federated_receipt_archive(
        archive, sealed, model_sha=card["model_sha"], trusted_leaves=selection, **REPLAY,
    )
    assert leaves == tuple(release.MerkleLeafInput(
        "verified_by_server", r.leaf_id, r.wire_sha256, hashlib.sha256(r.canonical_bytes()).hexdigest(),
        r.verification_mode, 1700000000,
    ) for r in receipts)
    proof = release.build_inclusion_proof(leaves, 2)
    assert replay(paths, selection, proof=proof) == sealed
    assert release.verify_inclusion_proof(leaves[2], proof, sealed.merkle_root_sha256)
    with pytest.raises(ValueError, match="inclusion proof"):
        replay(paths, selection, proof=replace(proof, index=0))
    credit = release.VolunteerPoolAttribution.from_shipcard_slot(sealed, total_unit_count=4)
    assert credit.publisher_hf_namespace == "research-team"
    assert credit.verified_unit_count == 3 and credit.unique_pseudonymous_contributors == 1
    assert credit.participating_hardware_classes == {"sm120": 2, "sm121": 1}
    assert credit.provenance_merkle_root == release.build_provenance_merkle_tree(leaves)
    copy = archive.with_name("second.jsonl")
    assert seal((path, copy), receipts, selection) == sealed
    assert copy.read_bytes() == raw


@pytest.mark.parametrize("case", ["worker", "candidate", "guard", "signature", "selection", "duplicate", "missing"])
def test_only_selected_signed_server_leaves_can_publish(paths, receipts, selection, case):
    first = receipts[0]
    if case == "worker":
        roles = tuple(wire.RoleUploadEntry(role, role, 1, "a" * 64, False) for role in wire.EXPERT_ROLE_ORDER)
        upload = wire.UploadReceiptMeta(RATE, 3, "b" * 64, roles)
        worker = wire.worker_key_id_from_public_key(REPLAY["verifier_public_key"])
        receipts[0] = wire.WorkerClaimEnvelope(worker, "c" * 64, RUNTIME, upload).signed(SEED)
    elif case == "candidate":
        receipts[0] = replace(first, verification_mode="CANDIDATE").signed(SEED)
    elif case == "guard":
        receipts[0] = replace(first, fp64_row_collapse_guard_passed=False).signed(SEED)
    elif case == "signature":
        receipts[0] = replace(first, signature="0" * 128)
    elif case == "selection":
        receipts[0] = replace(first, wire_sha256="9" * 64).signed(SEED)
    elif case == "duplicate":
        receipts[1] = first
    else:
        receipts.pop()
    before = paths[0].read_bytes()
    with pytest.raises(ValueError, match="server receipt|duplicate cell|incomplete trusted"):
        seal(paths, receipts, selection)
    assert not paths[1].exists() and paths[0].read_bytes() == before


def test_replay_requires_external_pins(paths, sealed, selection):
    with pytest.raises(ValueError, match="trusted pool manifest"):
        replay(paths, selection, expected_trusted_pool_manifest_sha256="7" * 64)
    with pytest.raises(ValueError, match="ineligible"):
        replay(paths, selection, verifier_public_key=wire.ed25519_public_key(SEED[::-1]))
    selection["w3"]["wire_sha256"] = "7" * 64
    with pytest.raises(ValueError, match="trusted pool selection"):
        replay(paths, selection)


@pytest.mark.parametrize("options", [{}, {"trusted_leaves": None}, {"trusted_leaves": {}}, {"trusted_leaves": ["w1"]}])
def test_both_replay_paths_require_a_selection(paths, sealed, options):
    model_sha = shipcard.load_shipcard(paths[0])["model_sha"]
    with pytest.raises(ValueError, match="trusted_leaves"):
        shipcard.verify_federated_receipt_archive(paths[1], sealed, model_sha=model_sha, **REPLAY, **options)
    with pytest.raises(ValueError, match="trusted_leaves"):
        shipcard.verify_shipcard_federated_evidence(*paths, **REPLAY, **options)


def test_same_verifier_cannot_substitute_another_work_order(paths, selection, receipts):
    other = selection | {"w1": dict(selection["w1"], manifest_sha256="9" * 64)}
    receipts[0] = replace(receipts[0], manifest_sha256="9" * 64).signed(SEED)
    slot = seal(paths, receipts, other, campaign_id="other")
    assert replay(paths, other) == slot
    with pytest.raises(ValueError, match="trusted pool selection"):
        replay(paths, selection)


def test_sealed_pool_binds_signed_receipt_bytes(paths, selection, receipts):
    path, archive = paths
    leaves = {r.leaf_id: dict(rate_label=r.rate_label, wire_sha256=r.wire_sha256, receipt_sha256=r.sha256)
              for r in receipts}
    manifest = wire.codec.encoded(dict(pool_id="trusted", leaves=leaves))
    digest = hashlib.sha256(manifest).hexdigest()
    card = shipcard.load_shipcard(path)
    card["build"]["trusted_pool_manifest_sha256"] = digest
    shipcard.write_shipcard(path, card)
    write = dict(trusted_pool_manifest_sha256=digest, trusted_pool_manifest=manifest)
    read = dict(expected_trusted_pool_manifest_sha256=digest, trusted_pool_manifest=manifest)
    with pytest.raises(ValueError, match="manifest SHA-256"):
        seal(paths, receipts, selection, **dict(write, trusted_pool_manifest=manifest + b" "))
    slot = seal(paths, receipts, selection, **write)
    assert replay(paths, selection, **read) == slot
    with pytest.raises(ValueError, match="manifest SHA-256"):
        replay(paths, selection, **dict(read, trusted_pool_manifest=manifest + b" "))
    receipts[0] = replace(receipts[0], verified_utc_s=1700000001).signed(SEED)
    other = path, archive.with_name("other.jsonl")
    with pytest.raises(ValueError, match="receipt differs from the trusted pool manifest"):
        seal(other, receipts, selection, **write)
    seal(other, receipts, selection, trusted_pool_manifest_sha256=digest)
    with pytest.raises(ValueError, match="receipt differs from the trusted pool manifest"):
        replay(other, selection, **read)


def test_one_leaf_has_no_siblings(paths, selection, receipts):
    selection = {"w1": selection["w1"]}
    slot = seal(paths, receipts[:1], selection, hardware_class_summary={"sm120": 1})
    proof = release.InclusionProof(0, 1, ())
    assert replay(paths, selection, proof=proof) == slot


def test_fill_and_seal_require_an_existing_build_pin(paths, sealed, selection, receipts):
    path, archive = paths
    card = shipcard.load_shipcard(path)
    record = card["slots"].pop(SLOT)
    del card["build"]["trusted_pool_manifest_sha256"]
    shipcard.write_shipcard(path, card)
    before = path.read_bytes()
    other = archive.with_name("unpinned.jsonl")
    with pytest.raises(ValueError, match="trusted pool manifest"):
        shipcard.fill_slot(path, SLOT, record)
    with pytest.raises(ValueError, match="trusted pool manifest"):
        seal((path, other), receipts, selection)
    assert path.read_bytes() == before and not other.exists()


def replace_archive(paths, raw, **changes):
    path, archive = paths
    archive.write_bytes(raw)
    card = shipcard.load_shipcard(path)
    card["slots"][SLOT]["metrics"].update(
        receipt_archive_byte_size=len(raw), receipt_archive_sha256=hashlib.sha256(raw).hexdigest(), **changes,
    )
    shipcard.write_shipcard(path, card)


@pytest.mark.parametrize("field", ["leaf_id", "role"])
def test_duplicates_fail_before_signature_verification(paths, sealed, selection, receipts, field):
    receipts[1] = replace(receipts[1], **{field: "w1"}, signature="0" * 128)
    with pytest.raises(ValueError, match="duplicate"):
        seal((paths[0], paths[1].with_name("duplicate.jsonl")), receipts, selection)
    lines = paths[1].read_bytes().splitlines(keepends=True)
    entry = json.loads(lines[2])
    entry["receipt"][field] = "w1"
    entry["receipt"]["signature"] = "0" * 128
    lines[2] = json.dumps(entry).encode() + b"\n"
    replace_archive(paths, b"".join(lines))
    with pytest.raises(ValueError, match="duplicate"):
        replay(paths, selection)


DEEP_JSON = b"[" * 10000 + b"]" * 10000


@pytest.mark.parametrize("line,error", [(b" " * (64 * 1024), "64 KiB"), (DEEP_JSON, "invalid JSON depth")],
                         ids=["oversized", "deep"])
def test_archive_rejects_oversized_or_deep_entries(paths, sealed, selection, line, error):
    header = paths[1].read_bytes().splitlines()[0]
    replace_archive(paths, header + b"\n" + line + b"\n")
    with pytest.raises(ValueError, match=error):
        replay(paths, selection)


def test_card_and_pool_reject_deep_json(paths, selection, receipts):
    with pytest.raises(ValueError, match="invalid JSON depth"):
        seal(paths, receipts, selection, trusted_pool_manifest=DEEP_JSON,
             trusted_pool_manifest_sha256=hashlib.sha256(DEEP_JSON).hexdigest())
    paths[0].write_bytes(DEEP_JSON)
    with pytest.raises(ValueError, match="invalid JSON depth"):
        replay(paths, selection)


def test_fallback_receipts_cannot_claim_contributors(paths, selection, receipts):
    selection = {"w2": selection["w2"]}
    options = dict(hardware_class_summary={"sm120": 1})
    with pytest.raises(ValueError, match="distinct worker claims"):
        seal(paths, receipts[-1:], selection, **options)
    slot = seal(paths, receipts[-1:], selection, unique_pseudonymous_contributors=0, **options)
    assert replay(paths, selection) == slot
    raw = paths[1].read_bytes().replace(b'"unique_pseudonymous_contributors":0', b'"unique_pseudonymous_contributors":1')
    replace_archive(paths, raw, unique_pseudonymous_contributors=1)
    with pytest.raises(ValueError, match="distinct worker claims"):
        replay(paths, selection)


def test_replay_requires_mode_a(paths, sealed, selection):
    raw = paths[1].read_bytes().replace(b"MODE_A_TRUSTED_REENCODE", b"OTHER", 1)
    replace_archive(paths, raw, acceptance_mode="OTHER")
    with pytest.raises(ValueError, match="acceptance mode"):
        replay(paths, selection)


def test_replay_checks_build_attribution(paths, sealed, selection):
    path, _ = paths
    card = shipcard.load_shipcard(path)
    credit = release.VolunteerPoolAttribution.from_shipcard_slot(sealed, total_unit_count=4)
    declared = dict(vars(credit), participating_hardware_classes=dict(credit.participating_hardware_classes))
    card["build"].update(volunteer_pool_attribution=declared, total_unit_count=4)
    shipcard.write_shipcard(path, card)
    assert replay(paths, selection) == sealed
    declared["campaign_id"] = "other"
    shipcard.write_shipcard(path, card)
    with pytest.raises(ValueError, match="volunteer pool attribution"):
        replay(paths, selection)


@pytest.mark.parametrize("case", ["size", "hash", "signature", "version", "root"])
def test_archive_and_receipt_checks_are_independent(paths, sealed, receipts, selection, case):
    path, archive = paths
    card = shipcard.load_shipcard(path)
    metrics = card["slots"][SLOT]["metrics"]
    raw = archive.read_bytes()
    if case == "size":
        archive.write_bytes(raw[:-1])
        error = "byte size"
    elif case == "hash":
        archive.write_bytes(raw[:-1] + b" ")
        error = "SHA-256"
    elif case == "root":
        metrics["merkle_root_sha256"] = "9" * 64
        error = "Merkle root"
    else:
        if case == "signature":
            raw = raw.replace(receipts[0].signature.encode(), b"0" * 128)
            error = "ineligible"
        else:
            raw = raw.replace(b"receipt_archive/1", b"receipt_archive/2")
            error = "header"
        archive.write_bytes(raw)
        metrics["receipt_archive_sha256"] = hashlib.sha256(raw).hexdigest()
    shipcard.write_shipcard(path, card)
    with pytest.raises(ValueError, match=error):
        replay(paths, selection)


@pytest.mark.parametrize("key,value", [
    ("schema_version", 2), ("merkle_root_sha256", ""), ("unique_pseudonymous_contributors", 4),
    ("receipt_archive_sha256", "bad"), ("policy_digest_sha256", "bad"), ("trusted_pool_manifest_sha256", "5" * 64),
    ("publisher_hf_namespace", "wrong/name"), ("verified_leaf_count", 0),
])
def test_registered_verifier_refuses_invalid_evidence(paths, sealed, key, value):
    card = shipcard.load_shipcard(paths[0])
    record = card["slots"][SLOT]
    record["metrics"][key] = value
    assert shipcard_slots.ship_slot(SLOT).preflight(record, card=card)
    assert shipcard.verify(card, required=[SLOT])


def test_slot_and_card_caps_preserve_the_previous_card(paths, sealed):
    path, _ = paths
    card = shipcard.load_shipcard(path)
    record = card["slots"][SLOT]
    payload = record["metrics"]
    payload["receipt_archive_uri"] += "a" * (8192 - len(sealed.encoded()))
    shipcard.fill_slot(path, SLOT, record)
    before = path.read_bytes()
    payload["receipt_archive_uri"] += "a"
    assert shipcard_slots.ship_slot(SLOT).preflight(record, card=card)
    with pytest.raises(ValueError, match="slot_bytes"):
        shipcard.fill_slot(path, SLOT, record)
    card = shipcard.load_shipcard(path)
    card["build"]["extra"] = "x" * shipcard.SHIPCARD_RESERVED_BYTES
    with pytest.raises(ValueError, match="256 KiB"):
        shipcard.write_shipcard(path, card)
    assert path.read_bytes() == before


def test_seal_checks_unpadded_size_before_publishing(paths, receipts, selection):
    path, archive = paths
    card = shipcard.load_shipcard(path)
    card["build"]["extra"] = ""
    size = len(json.dumps(card, separators=(",", ":"))) + 1
    card["build"]["extra"] = "x" * (shipcard.SHIPCARD_RESERVED_BYTES - size)
    shipcard.write_shipcard(path, card)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="256 KiB"):
        seal(paths, receipts, selection)
    assert not archive.exists() and path.read_bytes() == before


def test_build_pin_requires_evidence_and_legacy_cards_keep_their_slots(paths, selection):
    path, _ = paths
    card = shipcard.load_shipcard(path)
    del card["slots"][SLOT]
    assert f"{SLOT}: UNFILLED" in shipcard.verify(card)
    with pytest.raises(ValueError, match="missing federated_provenance"):
        replay(paths, selection)
    legacy = shipcard.build_shipcard(path.parent)
    assert SLOT not in legacy["slots"] and SLOT not in shipcard.required_slots(legacy)
    assert shipcard.verify(legacy) == [f"{slot}: UNFILLED" for slot in shipcard.REQUIRED_SLOTS]
