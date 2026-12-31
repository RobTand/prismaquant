"""Protocol records only. Each xdist worker needs one CPU and less than 256 MiB. No network."""

from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from prismaquant import dag_federated_contracts as contracts, dag_federated_protocol as wire
from prismaquant.urtq_names import QUARTER_RATES, RATES, RATES_V11, format_urtq_name


GOLDEN = Path(__file__).parent / "dag_fixtures" / "dag_federated_v2_golden.json"
# The fixture uses Ed25519 signatures over DSSE v1 PAE and compact, sorted ASCII JSON.
SEEDS = {name: bytes(range(i, i + 32)) for name, i in (("controller", 0), ("worker", 32), ("verifier", 64))}
UNSIGNED = {"source": wire.SourceWeightIdentity, "input_manifest": wire.ComputeInputManifestV2,
            "capability": wire.HardwareCapabilityRecord}
SIGNED = {
    "manifest": (wire.WorkManifestV2, "controller"),
    "boinc_offer": (wire.BoincWorkOfferRef, "controller"),
    "lease_grant": (wire.ControllerSignedLeaseGrant, "controller"),
    "consent": (wire.VolunteerCampaignConsent, "worker"),
    "supervisor_start": (wire.SupervisorStartRequest, "worker"),
    "yield_report": (wire.LeaseYieldReport, "worker"),
    "worker_claim": (wire.WorkerClaimEnvelope, "worker"),
    "server_receipt": (wire.ServerVerifiedReceipt, "verifier"),
    "status": (wire.PublicCampaignStatusSnapshot, "controller"),
}
RATE = "URTQ1_KA2_MAAAA"
DIGEST = "e" * 64


@pytest.fixture
def golden():
    doc = wire.loads(GOLDEN.read_bytes())
    return SimpleNamespace(
        **{name: cls.parse(doc[name]) for name, (cls, _) in SIGNED.items()},
        **{name: bytes.fromhex(key) for name, key in doc["public_keys"].items()},
        **{name: cls.parse(doc[name]) for name, cls in UNSIGNED.items()},
    )


def roundtrip(record):
    assert type(record).parse(wire.loads(record.canonical_bytes())) == record
    return record


def test_golden_bytes_signatures_and_links(golden):
    public = {name: wire.ed25519_public_key(seed).hex() for name, seed in SEEDS.items()}
    doc = dict(public_keys=public, **{name: asdict(getattr(golden, name)) for name in UNSIGNED})
    for name, (_, role) in SIGNED.items():
        record = getattr(golden, name)
        key = getattr(golden, role)
        assert record.protocol == "pq.federated.v2" and record.authentic(key)
        assert not record.authentic(golden.worker if role != "worker" else golden.verifier)
        assert not replace(record, signature="0" * 128).authentic(key)
        if role == "worker":
            assert not record.signed(SEEDS["verifier"]).authentic(golden.verifier)
        doc[name] = asdict(replace(record, signature="").signed(SEEDS[role]))
    assert wire.codec.encoded(doc) + b"\n" == GOLDEN.read_bytes()
    assert wire.worker_key_id_from_public_key(golden.worker) == golden.lease_grant.worker_key_id == (
        "wk-24f6ed6acbfe1009c030d7ca567c33ca")
    golden.input_manifest.require_for(golden.manifest)
    assert golden.manifest.binding.source_weight_digest == golden.source.source_weight_digest
    assert golden.lease_grant.manifest_sha256 == golden.manifest.sha256 == golden.server_receipt.manifest_sha256
    assert golden.worker_claim.lease_sha256 == golden.lease_grant.sha256 == golden.yield_report.lease_sha256
    assert golden.server_receipt.worker_claim_sha256 == golden.worker_claim.sha256


@pytest.mark.parametrize("seed,public,message,signature", [
    ("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
     "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
     "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
    ("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
     "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
     "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
], ids=["empty", "one-byte"])
def test_rfc8032_section_7_1(seed, public, message, signature, monkeypatch):
    seed, public, message, signature = map(bytes.fromhex, (seed, public, message, signature))
    assert wire.ed25519_public_key(seed) == public
    assert wire._ed25519_sign(message, seed) == signature
    assert wire._ed25519_verify(message, signature, public)
    assert not wire._ed25519_verify(message + b"x", signature, public)
    monkeypatch.setattr(wire, "_private_key", lambda _: None)
    assert wire.ed25519_public_key(seed) == public
    assert wire._ed25519_sign(message, seed) == signature


def test_dsse_byte_lengths_and_domains():
    raw, tag = b"\x00\xff ", "application/json"
    assert wire.dsse_pae(tag, raw) == b"DSSEv1 16 application/json 3 \x00\xff "
    assert wire.dsse_pae("é", b"") == b"DSSEv1 2 \xc3\xa9 0 "
    key = wire.ed25519_public_key(SEEDS["worker"])
    sig = wire.sign_dsse_ed25519(tag, raw, SEEDS["worker"])
    assert wire.verify_dsse_ed25519(tag, raw, sig, key)
    for media, body, signature in ((tag + "x", raw, sig), (tag, raw[:-1], sig), (tag, raw, sig.upper()),
                                   (tag, raw, sig[:-2]), (tag, raw, None)):
        assert not wire.verify_dsse_ed25519(media, body, signature, key)
    with pytest.raises(ValueError):
        wire.dsse_pae(tag, {"raw": "text"})


def test_v1_stays_explicit_and_compatible():
    assert wire.negotiate_protocol([wire.PROTOCOL_V1, wire.PROTOCOL_V2], allow_v1=True) == wire.PROTOCOL_V2
    assert wire.negotiate_protocol([wire.PROTOCOL_V1], allow_v1=True) == "pq.federated.v1"
    for versions in (["pq.federated.v1"], ["v3"], [], wire.PROTOCOL_V2):
        with pytest.raises(ValueError):
            wire.negotiate_protocol(versions)
    legacy = wire.LeaseYield("lease", "fed-peer", "wake", True)
    assert wire.codec.encoded(asdict(legacy)) == (
        b'{"exit_code":75,"lease_id":"lease","reason":"wake","vram_released":true,"worker_id":"fed-peer"}')
    receipt = wire.CanaryResult(DIGEST, "fed-peer", {}).signed(b"legacy")
    assert wire.CanaryResult.parse(asdict(receipt)).authentic(b"legacy", wire.HMAC)
    assert not receipt.authentic(b"legacy", "ed25519")


def test_exact_six_rate_expert_and_all_fourteen_rates(golden):
    assert len(RATES) == 14
    rates = wire.validate_rate_menu([format_urtq_name(r) for r in RATES])
    assert rates == RATES and all(type(a) is type(b) for a, b in zip(rates, RATES))
    assert wire.output_bytes(2048, 512, RATE) == wire.output_bytes(512, 2048, 2.5) == 332804
    assert golden.manifest.expected_rate_bytes_map == golden.lease_grant.expected_rate_bytes_map
    assert golden.manifest.output_bytes == 5400648
    for menu in ((), (1.0,), (True,), (7.5,), (9,), ("1.0",), (2.5, RATE), ([1],), (1, 1)):
        with pytest.raises(ValueError):
            replace(golden.manifest.computation, candidate_rate_menu=menu)
    for k in (0, 17, True, 16.0):
        with pytest.raises(ValueError):
            replace(golden.manifest, k=k)


def test_v11_menu_roundtrips_without_changing_the_v10_roster(golden):
    assert contracts.FEDERATED_URTQ_RATES == RATES
    assert contracts.FEDERATED_URTQ_QUARTER_RATES == QUARTER_RATES == (0.5, 0.75, 1.25, 1.75)
    assert contracts.FEDERATED_URTQ_RATES_V11 == RATES_V11 and len(RATES_V11) == 18
    names = [format_urtq_name(r, allow_v11=True) for r in RATES_V11]
    assert wire.validate_rate_menu(names) == RATES_V11
    for rate, label in zip(RATES_V11, names, strict=True):
        assert contracts.fed_is_v11_quarter_rate(rate) == (rate in QUARTER_RATES)
        assert contracts.fed_urtq_rate(rate) == contracts.fed_parse_urtq_name(label) == rate
        assert contracts.fed_format_urtq_name(rate) == label
    with pytest.raises(ValueError, match="invalid rate menu"):
        wire.validate_rate_menu([*RATES_V11, 1])
    with pytest.raises(ValueError, match="duplicate rate"):
        wire.validate_rate_menu([0.5, "URTQ1_KA0_M5555"])
    comp = replace(golden.manifest.computation, candidate_rate_menu=RATES_V11)
    manifest = roundtrip(replace(golden.manifest, computation=comp).signed(SEEDS["controller"]))
    assert manifest.authentic(golden.controller) and list(manifest.expected_rate_bytes_map) == names
    assert roundtrip(replace(golden.capability, rate_menu=names)).rate_menu == RATES_V11


def test_indexless_weights_readme_commits_and_budgets(golden):
    source, computation = golden.source, golden.manifest.computation
    entry, = source.weight_files
    assert entry.filename == "model.safetensors"
    publisher = roundtrip(wire.CampaignPublisherSpec("Open Lab", "leader-01", "open-lab/Example-PQX",
                                                     "Apache-2.0", "open-lab"))
    assert publisher.bind("example-01", source, "2" * 40) == golden.manifest.binding
    revised = publisher.bind("example-01", source, "b" * 40)
    assert revised != golden.manifest.binding and revised.source_weight_digest == computation.source_weight_digest
    assert not replace(golden.manifest, binding=revised).authentic(golden.controller)
    with pytest.raises(ValueError):
        wire.SourceWeightIdentity.parse({**asdict(source), "source_commit_sha": "b" * 40})
    other = replace(entry, filename="a.safetensors")
    combined = roundtrip(replace(source, weight_files=[entry, other]))
    assert combined.weight_files == (other, entry)
    assert combined.source_weight_digest == replace(source, weight_files=[other, entry]).source_weight_digest
    for files in ((replace(entry, byte_size=1),), (replace(entry, lfs_sha256=DIGEST),), (other,)):
        assert replace(source, weight_files=files).source_weight_digest != source.source_weight_digest
    for files in ((), (entry, entry)):
        with pytest.raises(ValueError):
            replace(source, weight_files=files)
    for filename in ("/model.safetensors", "../model.safetensors", "weights.bin", "model.py"):
        with pytest.raises(ValueError):
            replace(entry, filename=filename)
    for update in (dict(candidate_rate_menu=(1, 2)), dict(ffn_anticluster_permutation_sha256=DIGEST),
                   dict(numeric_contract_sha256=DIGEST), dict(topology_sha256=DIGEST),
                   dict(preprocessing_sha256=DIGEST), dict(calibration_contract_sha256=DIGEST)):
        assert replace(computation, **update).computation_digest != computation.computation_digest
    release = roundtrip(wire.ReleaseIdentity(computation.computation_digest, 3, ("sm_120",), DIGEST, DIGEST, DIGEST))
    assert release.release_digest == replace(release, target_bpp=3.0).release_digest
    for update in (dict(target_bpp=4), dict(platform_constraints=("gfx1201",)), dict(export_policy_sha256="a" * 64)):
        changed = replace(release, **update)
        assert changed.computation_digest == release.computation_digest
        assert changed.release_digest != release.release_digest


def test_public_work_requires_pins_and_has_no_command_channel(golden):
    doc = wire.loads(golden.manifest.canonical_bytes())
    for key in ("binding", "protocol", "signature", "payload_type", "input_manifest_sha256"):
        with pytest.raises(ValueError):
            wire.WorkManifestV2.parse({k: v for k, v in doc.items() if k != key})
    for update in (dict(binding=None), dict(operation="sh -c true"), dict(operation="dense_linear_encode"),
                   dict(script="exec"), dict(dockerfile="FROM x"), dict(params={}), dict(command="run"),
                   dict(trust_remote_code=True), dict(col_chunk=0), dict(protocol=wire.PROTOCOL_V1), dict(signature=""),
                   dict(computation=doc["computation"] | {"auto_map": {}}),
                   dict(software=doc["software"] | {"trust_remote_code": True})):
        with pytest.raises(ValueError):
            wire.WorkManifestV2.parse(doc | update)
    for update in (dict(public_source_hf_repo=""), dict(public_target_hf_repo=""), dict(public_source_hf_repo="a/../b"),
                   dict(public_target_hf_repo="https://hub.invalid/a/b"), dict(publisher_hf_namespace="other"),
                   dict(source_commit_sha="main"), dict(source_weight_digest=DIGEST), dict(campaign_leader_id=""),
                   *(dict(upstream_open_license=s) for s in ("", " ", "closed", "LicenseRef-PrismaQuant-Weights-1.0"))):
        with pytest.raises(ValueError):
            wire.WorkManifestV2.parse(doc | {"binding": doc["binding"] | update})
    with pytest.raises(TypeError):
        wire.CampaignPublisherSpec("Example", "lead", "other/demo", "MIT")
    with pytest.raises(ValueError):
        wire.CampaignPublisherSpec("Example", "lead", "other/demo", "MIT", "example")
    for update in (dict(tuf_metadata_version=0), dict(min_client_version=""), dict(slsa_v1_1_dsse_sha256="x"),
                   dict(cosign_oidc_issuer="http://invalid.example.org")):
        with pytest.raises(ValueError):
            replace(golden.manifest.software, **update)


def test_closed_input_manifest_binds_sorted_inclusive_slices(golden):
    inputs = golden.input_manifest
    entries = inputs.entries
    assert tuple(e.role.value for e in entries) == ("GRAM_H13", "GRAM_H2", "WEIGHT_W1", "WEIGHT_W2", "WEIGHT_W3")
    assert replace(inputs, entries=entries[::-1]).sha256 == golden.manifest.input_manifest_sha256
    with pytest.raises(ValueError):
        wire.ComputeInputManifestV2.parse(asdict(inputs) | {"entries": asdict(inputs)["entries"][::-1]})
    gram, weight = entries[0], entries[2]
    assert weight.sha256 == "2" * 64 and weight.gram_packing is wire.GramPacking.NONE
    roundtrip(replace(weight, byte_start=42, byte_end=42, byte_size=1))
    for update in (dict(byte_start=-1), dict(byte_end=weight.byte_size), dict(byte_size=0), dict(sha256="bad"),
                   dict(byte_start=2, byte_end=1, byte_size=0), dict(role="WEIGHT_W4"), dict(gram_packing="FP32_FULL")):
        with pytest.raises(ValueError):
            replace(weight, **update)
    for role in ("GRAM_H13", "GRAM_H2", "PRIOR_H13", "PRIOR_H2"):
        with pytest.raises(ValueError):
            replace(gram, role=role, gram_packing="NONE")
    for invalid in (entries + (gram,), *(entries[:i] + entries[i + 1:] for i in range(len(entries)))):
        with pytest.raises(ValueError):
            replace(inputs, entries=invalid)
    priors = tuple(replace(gram, role=r) for r in ("PRIOR_H13", "PRIOR_H2"))
    extended = roundtrip(replace(inputs, entries=entries + priors))
    with pytest.raises(ValueError):
        extended.require_for(golden.manifest)
    for changed in (replace(inputs, cell_id="other"), replace(inputs, source_weight_digest=DIGEST)):
        with pytest.raises(ValueError):
            changed.require_for(replace(golden.manifest, input_manifest_sha256=changed.sha256))


def test_canary_and_device_capabilities(golden):
    volunteer = roundtrip(wire.WorkerIdentity("key-02", "PUBLIC_VOLUNTEER", ()))
    qualified = volunteer.after_canary([golden.manifest.operation])
    assert qualified.trust_class is wire.TrustClass.PUBLIC_VOLUNTEER and qualified.worker_key_id == "key-02"
    assert qualified.qualified_ops == ("routed_moe_encode",)
    for trust in (wire.TrustClass.TRUSTED_FLEET, wire.TrustClass.TRUSTED_REMOTE_FLEET):
        with pytest.raises(ValueError, match="canaries cannot change trust"):
            qualified.after_canary(qualified.qualified_ops, trust_class=trust)
    with pytest.raises(ValueError):
        qualified.after_canary(["run"])
    cap = roundtrip(wire.HardwareCapabilityRecord("linux", "aarch64", "sm_121a", "13.1", "595", DIGEST,
                                                 "fp64", (2048, 512), (1, 1.5), 128, True, True, False, False, 0))
    assert cap.capability_key == ("linux", "aarch64", "sm_121a", "13.1", "595", DIGEST, "fp64",
                                  (2048, 512), (1, 1.5), 128, True)
    assert replace(cap, encoding=False, serving=True, verification=True).capability_key == cap.capability_key
    assert replace(cap, uma_flag=False, host_spill_gib=32).capability_key != cap.capability_key
    for update in (dict(host_spill_gib=1), dict(rate_menu=(2.0,)), dict(shape_bounds=(1, 64)), dict(serving=1)):
        with pytest.raises(ValueError):
            replace(cap, **update)


def test_boinc_never_competes_with_controller(golden):
    offer = golden.boinc_offer
    assert offer.boinc_result_authority == "ADVISORY_ONLY"
    for name in ("min_quorum", "target_nresults", "max_total_results", "max_success_results", "max_error_results"):
        for invalid in (0, True, 1.0, 2):
            with pytest.raises(ValueError):
                replace(offer, **{name: invalid})
    for update in (dict(boinc_project_url="https://key@example.org"), dict(boinc_project_url="http://example.org"),
                   dict(boinc_app_name="universal"), dict(boinc_wu_name="sh -c"), dict(boinc_result_authority="GRANT"),
                   dict(boinc_wu_name="pq_other", boinc_result_name="pq_other_0"),
                   dict(boinc_result_name=offer.boinc_wu_name + "_1"), dict(offer_generation=0),
                   dict(offer_issued_utc_s=0), dict(offer_expires_utc_s=offer.offer_issued_utc_s),
                   dict(supersedes_offer_id_or_none=DIGEST), dict(offer_generation=2),
                   dict(offer_generation=2, supersedes_offer_id_or_none=offer.offer_id)):
        with pytest.raises(ValueError):
            replace(offer, **update)
    with pytest.raises(ValueError):
        replace(golden.lease_grant, binding_mode="DIRECT")
    with pytest.raises(ValueError):
        replace(golden.lease_grant, boinc_offer_id_or_none=None)


def offer_with_id(offer, token, **changes):
    return replace(offer, offer_id=token, boinc_wu_name="pq_" + token, boinc_result_name="pq_" + token + "_0",
                   **changes)


def test_offer_tokens_and_one_upload_per_rate(golden, monkeypatch):
    monkeypatch.setattr(wire.secrets, "token_hex", lambda n: "ab" * n)
    assert wire.mint_boinc_offer_id() == "ab" * 16
    assert wire.mint_boinc_offer_id(32) == "ab" * 32
    for size in (15, 33, True, 16.0):
        with pytest.raises(ValueError):
            wire.mint_boinc_offer_id(size)
    lease = golden.lease_grant
    for token in ("offer-44", "a" * 31, "A" * 32, "a" * 65):
        with pytest.raises(ValueError):
            offer_with_id(golden.boinc_offer, token)
        with pytest.raises(ValueError):
            replace(golden.boinc_offer, offer_generation=2, supersedes_offer_id_or_none=token)
        with pytest.raises(ValueError):
            replace(lease, upload_token_id=token)
        with pytest.raises(ValueError):
            wire.upload_consumption_key(token, RATE)
        for field in ("offer_id", "nonce"):
            with pytest.raises(ValueError):
                replace(golden.supervisor_start, **{field: token})
    token = lease.upload_token_id
    assert wire.upload_consumption_key(token, RATE) == (token, RATE)
    assert len({wire.upload_consumption_key(token, r) for r in lease.expected_rate_bytes_map}) == 6
    for invalid in (2.5, "2.5", "urtq1"):
        with pytest.raises(ValueError):
            wire.upload_consumption_key(token, invalid)


def test_controller_reissues_until_last_generation(golden):
    first = golden.boinc_offer
    deadline = first.offer_expires_utc_s
    resolve = wire.resolve_expired_boinc_offer
    for now, limit in ((deadline - 1, 2), (deadline, 0), (deadline, True)):
        with pytest.raises(ValueError):
            resolve(first, controller_utc_s=now, max_offer_generations=limit)
    assert resolve(first, controller_utc_s=deadline, max_offer_generations=2) is wire.OfferExpiryAction.REISSUE
    last = offer_with_id(first, DIGEST, offer_generation=2, supersedes_offer_id_or_none=first.offer_id,
                         offer_issued_utc_s=deadline, offer_expires_utc_s=deadline + 60).signed(SEEDS["controller"])
    assert roundtrip(last).authentic(golden.controller)
    for limit in (1, 2):
        assert resolve(last, controller_utc_s=deadline + 60,
                       max_offer_generations=limit) is wire.OfferExpiryAction.TRUSTED_FALLBACK


def test_start_authenticates_worker_consent_capability_and_offer(golden):
    start = golden.supervisor_start
    args = dict(offer=golden.boinc_offer, manifest=golden.manifest, consent=golden.consent,
                capability=golden.capability, worker_public_key=golden.worker, controller_public_key=golden.controller)
    start.require_valid_start(**args)
    manifest = golden.manifest.signed(SEEDS["worker"])
    offer = replace(golden.boinc_offer, manifest_sha256=manifest.sha256).signed(SEEDS["controller"])
    request = replace(start, manifest_sha256=manifest.sha256).signed(SEEDS["worker"])
    with pytest.raises(ValueError):
        request.require_valid_start(**(args | dict(offer=offer, manifest=manifest)))
    for update in (dict(worker_public_key=golden.verifier), dict(controller_public_key=golden.verifier),
                   dict(offer=replace(golden.boinc_offer, offer_issued_utc_s=1)),
                   dict(capability=replace(golden.capability, encoding=False)),
                   dict(consent=replace(golden.consent, max_power_watts=90).signed(SEEDS["worker"]))):
        with pytest.raises(ValueError):
            start.require_valid_start(**(args | update))
    for update in (dict(offer_id=DIGEST), dict(worker_key_id="other"), dict(manifest_sha256=DIGEST),
                   dict(consent_sha256=DIGEST), dict(capability_sha256=DIGEST)):
        with pytest.raises(ValueError):
            replace(start, **update).signed(SEEDS["worker"]).require_valid_start(**args)
    for consent in (replace(golden.consent, accepted_utc_s=1),
                    replace(golden.consent, campaign_id="other").signed(SEEDS["worker"])):
        request = replace(start, consent_sha256=consent.sha256).signed(SEEDS["worker"])
        with pytest.raises(ValueError):
            request.require_valid_start(**(args | {"consent": consent}))
    with pytest.raises(ValueError):
        replace(start, nonce=DIGEST).require_valid_start(**args)
    with pytest.raises(ValueError):
        replace(start, requested_utc_s=0)


def authorize(golden, lease, **changes):
    worker = wire.WorkerIdentity(golden.lease_grant.worker_key_id, "PUBLIC_VOLUNTEER", ("routed_moe_encode",))
    args = dict(manifest=golden.manifest, worker=worker,
                controller_key=golden.controller, controller_utc_s=1800000001, offer=golden.boinc_offer,
                consent=golden.consent, worker_public_key=golden.worker)
    lease.require_authorized(**(args | changes))


def test_late_lease_requires_pinned_worker_consent_and_controller(golden):
    lease, offer = golden.lease_grant, golden.boinc_offer
    authorize(golden, lease)
    for update in (dict(controller_utc_s=lease.expires_utc_s), dict(controller_utc_s=lease.issued_utc_s - 1),
                   dict(controller_key=golden.worker), dict(worker_public_key=golden.verifier),
                   dict(manifest=replace(golden.manifest, input_manifest_sha256=DIGEST)),
                   dict(offer=None), dict(consent=None), dict(offer=replace(offer, offer_issued_utc_s=1)),
                   dict(offer=offer_with_id(offer, DIGEST).signed(SEEDS["controller"])),
                   dict(worker=wire.WorkerIdentity(lease.worker_key_id, "PUBLIC_VOLUNTEER", ()))):
        with pytest.raises(ValueError):
            authorize(golden, lease, **update)
    for update in (dict(worker_key_id="other"), dict(campaign_leader_id="other"), dict(campaign_id="other"),
                   dict(public_source_hf_repo="other/model"), dict(public_target_hf_repo="other/release"),
                   dict(upstream_open_license="MIT"), dict(accepted_utc_s=1800000002)):
        with pytest.raises(ValueError):
            authorize(golden, lease, consent=replace(golden.consent, **update).signed(SEEDS["worker"]))
    for update in (dict(max_gpu_temp_c=95), dict(max_power_watts=250), dict(accepted_utc_s=1)):
        assert not replace(golden.consent, **update).authentic(golden.worker)
    for update in (dict(cell_id="other"), dict(trust_class="TRUSTED_FLEET"), dict(manifest_sha256=DIGEST),
                   dict(expected_rate_bytes_map={RATE: 1})):
        with pytest.raises(ValueError):
            authorize(golden, replace(lease, **update).signed(SEEDS["controller"]))
    direct = replace(lease, boinc_offer_id_or_none=None, binding_mode="DIRECT").signed(SEEDS["controller"])
    authorize(golden, direct, offer=None)
    with pytest.raises(ValueError):
        authorize(golden, direct)
    with pytest.raises(TypeError):
        lease.expected_rate_bytes_map[RATE] = 1


def test_only_grant_uses_the_offer_deadline(golden):
    grant, offer = golden.lease_grant, golden.boinc_offer
    issued, deadline = offer.offer_issued_utc_s, offer.offer_expires_utc_s
    for when in (issued, deadline - 1):
        authorize(golden, replace(grant, issued_utc_s=when).signed(SEEDS["controller"]), controller_utc_s=deadline)
    for when in (issued - 1, deadline):
        with pytest.raises(ValueError, match="grant outside offer interval"):
            authorize(golden, replace(grant, issued_utc_s=when).signed(SEEDS["controller"]), controller_utc_s=deadline)
    renewal = replace(wire.LeaseTransitionRecord.parse(asdict(grant)), transition="RENEW", transition_seq=1,
                      prev_lease_sha256_or_none=grant.sha256, issued_utc_s=deadline + 1,
                      expires_utc_s=grant.expires_utc_s + 600).signed(SEEDS["controller"])
    authorize(golden, renewal, controller_utc_s=deadline + 1)
    for lease in (grant, renewal):
        for update in (dict(campaign_id="other"), dict(cell_id="other"), dict(manifest_sha256=DIGEST)):
            changed = replace(offer, **update).signed(SEEDS["controller"])
            with pytest.raises(ValueError, match="invalid BOINC offer"):
                authorize(golden, lease, offer=changed, controller_utc_s=deadline + 1)


def test_all_controller_transitions_bind_the_attempt(golden):
    grant = golden.lease_grant
    start = wire.LeaseTransitionRecord.parse(wire.loads(grant.canonical_bytes()))
    for action in wire.LeaseTransition:
        link = {} if action == wire.LeaseTransition.GRANT else dict(transition_seq=1,
                                                                   prev_lease_sha256_or_none=grant.sha256)
        record = roundtrip(replace(start, transition=action, **link).signed(SEEDS["controller"]))
        assert record.authentic(golden.controller)
        for update in (dict(attempt_id="other"), dict(upload_token_id=DIGEST), dict(expires_utc_s=1800001000)):
            assert not replace(record, **update).authentic(golden.controller)
        if action != wire.LeaseTransition.GRANT:
            assert not replace(start, transition=action, **link).authentic(golden.controller)
            assert not replace(record, prev_lease_sha256_or_none=DIGEST).authentic(golden.controller)
            assert not replace(record, transition_seq=2).authentic(golden.controller)
            for invalid in (dict(transition_seq=0), dict(prev_lease_sha256_or_none=None),
                            dict(prev_lease_sha256_or_none="bad")):
                with pytest.raises(ValueError):
                    replace(record, **invalid)
            with pytest.raises(ValueError):
                wire.ControllerSignedLeaseGrant.parse(wire.loads(record.canonical_bytes()))
        if action in (wire.LeaseTransition.GRANT, wire.LeaseTransition.RENEW):
            authorize(golden, record)
        else:
            with pytest.raises(ValueError):
                authorize(golden, record)
    for update in (dict(transition="RETRY"), dict(expires_utc_s=grant.issued_utc_s),
                   dict(transition_seq=1), dict(prev_lease_sha256_or_none=DIGEST), dict(transition="RENEW"),
                   dict(expected_rate_bytes_map={RATE: 0}), dict(expected_rate_bytes_map={"2.5": 1})):
        with pytest.raises(ValueError):
            replace(start, **update)


def test_guard_rejection_still_uploads_exact_bytes(golden):
    claim, lease = golden.worker_claim, golden.lease_grant
    assert wire.EXPERT_ROLE_ORDER == ("w1", "w3", "w2")
    assert wire.WIRE_PLANE_ORDER == ("ext.trellis", "urtq1", "su", "sv")
    assert (wire.WIRE_ENDIANNESS, wire.WIRE_SCALE_DTYPE) == ("little", "bfloat16")
    w1, w3, w2 = claim.upload.roles
    assert (w1.role, w3.role, w2.role) == wire.EXPERT_ROLE_ORDER
    assert w1.byte_size == w3.byte_size == w2.byte_size == 332804
    failed = replace(w3, guard_rejected=True)
    rejected = replace(claim.upload, roles=(w1, failed, w2))
    assert rejected.any_guard_rejected and not claim.upload.any_guard_rejected
    assert not replace(claim, upload=rejected).authentic(golden.worker)
    replace(claim, upload=rejected).signed(SEEDS["worker"]).require_for(lease, golden.manifest, golden.worker)
    for update in (dict(role="w4"), dict(leaf_id=""), dict(byte_size=0), dict(guard_rejected=1),
                   dict(wire_sha256=None), dict(wire_sha256="bad")):
        with pytest.raises(ValueError):
            replace(failed, **update)
    for roles in ((w1, w2, w3), (w1, w3), (w1, w3, w2, w1), (w1, w3, replace(w2, leaf_id=w1.leaf_id))):
        with pytest.raises(ValueError):
            replace(rejected, roles=roles)
    for update in (dict(byte_size=0), dict(byte_size=998411), dict(byte_size=False), dict(wire_sha256=None),
                   dict(wire_sha256="")):
        with pytest.raises(ValueError):
            replace(rejected, **update)
    for key in ("byte_size", "wire_sha256", "roles"):
        with pytest.raises(ValueError):
            wire.UploadReceiptMeta.parse({k: v for k, v in asdict(rejected).items() if k != key})
    with pytest.raises(ValueError):
        wire.UploadReceiptMeta.parse(asdict(rejected) | {"payload_b64": "AA=="})
    changed = replace(claim.worker_reported_runtime, image_or_wheel_sha256=DIGEST)
    for update in (dict(worker_key_id="other"), dict(lease_sha256=DIGEST), dict(worker_reported_runtime=changed),
                   dict(upload=replace(rejected, rate_label="URTQ1_KA1_M0000"))):
        with pytest.raises(ValueError):
            replace(claim, **update).signed(SEEDS["worker"]).require_for(lease, golden.manifest, golden.worker)


def test_shipcard_requires_exact_trusted_leaf(golden):
    claim, receipt = golden.worker_claim, golden.server_receipt
    claim.require_for(golden.lease_grant, golden.manifest, golden.worker)
    w1 = claim.upload.roles[0]
    pins = dict(manifest_sha256=golden.manifest.sha256, cell_id=golden.manifest.cell_id,
                leaf_id=w1.leaf_id, role="w1", rate_label=RATE, wire_sha256=w1.wire_sha256)
    assert receipt.verification_mode == "MODE_A_TRUSTED_REENCODE" and receipt.verified_utc_s == 1800000240
    assert wire.shipcard_eligible(receipt, golden.verifier, **pins)
    assert not wire.shipcard_eligible(claim, golden.worker, **pins)
    assert not wire.shipcard_eligible(receipt, golden.worker, **pins)
    fallback = replace(receipt, verification_mode="TRUSTED_FALLBACK_ENCODE",
                       worker_claim_sha256=None).signed(SEEDS["verifier"])
    assert wire.shipcard_eligible(roundtrip(fallback), golden.verifier, **pins)
    failed = replace(fallback, fp64_row_collapse_guard_passed=False).signed(SEEDS["verifier"])
    assert not wire.shipcard_eligible(failed, golden.verifier, **pins)
    for mode in ("CANDIDATE", "MODE_A_TRUSTED_REENCODE"):
        with pytest.raises(ValueError):
            replace(fallback, verification_mode=mode)
    for record in (fallback, receipt, replace(receipt, verification_mode="CANDIDATE")):
        with pytest.raises(ValueError):
            replace(record, worker_claim_sha256="bad")
    rescored = pins | {"wire_sha256": DIGEST}
    assert not wire.shipcard_eligible(receipt, golden.verifier, **rescored)
    trusted = replace(receipt, wire_sha256=DIGEST).signed(SEEDS["verifier"])
    assert wire.shipcard_eligible(trusted, golden.verifier, **rescored)
    for update in (dict(fp64_row_collapse_guard_passed=False), dict(verification_mode="CANDIDATE"),
                   dict(cell_id="other"), dict(leaf_id=claim.upload.roles[1].leaf_id), dict(role="w3"),
                   dict(wire_sha256=claim.upload.wire_sha256),
                   dict(wire_sha256=DIGEST), dict(manifest_sha256=DIGEST), dict(rate_label="URTQ1_KA1_M0000")):
        changed = replace(receipt, **update)
        assert not changed.authentic(golden.verifier)
        assert not wire.shipcard_eligible(changed.signed(SEEDS["verifier"]), golden.verifier, **pins)
    assert not replace(receipt, full_gram_distortion=0).authentic(golden.verifier)
    assert not replace(receipt, verified_utc_s=1).authentic(golden.verifier)
    assert not replace(receipt, worker_claim_sha256=DIGEST).authentic(golden.verifier)
    for update in (dict(verification_mode="QUORUM"), dict(full_gram_distortion=float("nan")), dict(role="w4"),
                   dict(evidence_layer=claim.evidence_layer), dict(payload_type=claim.payload_type)):
        with pytest.raises(ValueError):
            replace(receipt, **update)
    with pytest.raises(ValueError):
        replace(claim, evidence_layer="verified_by_server")


def test_one_expert_can_have_three_winning_rates(golden):
    winners = {}
    for index, rate in enumerate((2.5, 1, 3.5)):
        label = format_urtq_name(rate)
        total = golden.lease_grant.expected_rate_bytes_map[label]
        # Each projection has a trellis, the URTQ1 marker and BF16 scales of 1 and 2.
        payloads = [bytes([i]) * (total // 3 - 5124) + b"UTQ1" + b"\x80\x3f" * k + b"\x00\x40" * n
                    for i, k, n in ((1, 2048, 512), (3, 2048, 512), (2, 512, 2048))]
        roles = tuple(replace(r, byte_size=len(raw), wire_sha256=wire.bytes_sha256hex(raw))
                      for r, raw in zip(golden.worker_claim.upload.roles, payloads, strict=True))
        upload = wire.UploadReceiptMeta(label, total, wire.bytes_sha256hex(b"".join(payloads)), roles)
        claim = replace(golden.worker_claim, upload=upload).signed(SEEDS["worker"])
        claim.require_for(golden.lease_grant, golden.manifest, golden.worker)
        if rate == 2.5:
            assert claim == golden.worker_claim
        leaf = roles[index]
        pins = dict(cell_id=golden.manifest.cell_id, manifest_sha256=golden.manifest.sha256, rate_label=label,
                    leaf_id=leaf.leaf_id, role=leaf.role, wire_sha256=leaf.wire_sha256)
        receipt = replace(golden.server_receipt, worker_claim_sha256=claim.sha256, **pins).signed(SEEDS["verifier"])
        assert wire.shipcard_eligible(roundtrip(receipt), golden.verifier, **pins)
        assert all(not wire.shipcard_eligible(other, golden.verifier, **pins) for other in winners.values())
        winners[leaf.leaf_id] = receipt
    assert {leaf: r.rate_label for leaf, r in winners.items()} == {
        "layers.1.ffn.experts.3.w1": "URTQ1_KA2_MAAAA",
        "layers.1.ffn.experts.3.w3": "URTQ1_KA1_M0000",
        "layers.1.ffn.experts.3.w2": "URTQ1_KA3_MAAAA",
    }


def test_file_only_child_and_cancellation(golden):
    files = tuple(wire.SandboxInputFile(f"/inputs/{s.role}.bin", s.sha256, s.role, s.gram_packing)
                  for s in golden.input_manifest.entries)
    item = files[0]
    computation = golden.manifest.computation
    policy = roundtrip(wire.ChildCancellationPolicy())
    assert asdict(policy) == dict(signal_name="SIGTERM", grace_period_s=10, yield_exit_code=75,
                                  forced_stop_signal="SIGKILL")
    roundtrip(replace(policy, grace_period_s=1))
    for update in (dict(signal_name="SIGINT"), dict(grace_period_s=0), dict(yield_exit_code=0),
                   dict(yield_exit_code=75.0), dict(forced_stop_signal="SIGTERM")):
        with pytest.raises(ValueError):
            replace(policy, **update)
    request = roundtrip(wire.SandboxChildRequest("routed_moe_encode", files, "/out", 0, 100.5, 2048, 512, (2.5,),
                                                computation.numeric_contract_sha256,
                                                computation.encoder_contract_version, policy))
    assert roundtrip(replace(request, rate_menu=RATES_V11)).rate_menu == RATES_V11
    result = roundtrip(wire.SandboxChildResult(golden.worker_claim.upload))
    assert result.output_path(request) == "/out/URTQ1_KA2_MAAAA.bin"
    with pytest.raises(ValueError):
        result.output_path(replace(request, rate_menu=(1,)))
    for key in ("url", "credentials", "argv", "script", "token", "trust_remote_code"):
        with pytest.raises(ValueError):
            wire.SandboxChildRequest.parse(asdict(request) | {key: "x"})
    with pytest.raises(ValueError):
        wire.SandboxChildResult.parse(asdict(result) | {"output_path": "/private/key"})
    for path in ("https://example.org", "/tmp/../secrets", "relative", "/tmp/in;sh", "//host/share"):
        with pytest.raises(ValueError):
            replace(item, local_path=path)
    for f, packing in ((item, "NONE"), (files[2], "FP32_FULL")):
        with pytest.raises(ValueError):
            replace(f, gram_packing=packing)
    for update in (dict(input_files=[]), dict(output_dir="/inputs"), dict(operation="bash"), dict(gpu_device_num=True),
                   dict(gpu_device_num=-1), dict(deadline_monotonic_s=0), dict(input_files=files[1:]),
                   dict(input_files=files + (replace(item, local_path="/extra"),)),
                   dict(input_files=files + (replace(item, role="PRIOR_H13"),)),
                   dict(numeric_contract_sha256="bad"), dict(encoder_contract_version=""), dict(cancellation=None)):
        with pytest.raises(ValueError):
            replace(request, **update)


def test_worker_reports_bind_the_exact_lease_and_attempt(golden):
    lease, report = golden.lease_grant, golden.yield_report
    assert report.exit_code == 75 and report.completed_rates == (1, 2.5)
    for update in (dict(exit_code=0), dict(exit_monotonic_s=9), dict(vram_released_monotonic_s=10),
                   dict(completed_rates=(1.0,))):
        with pytest.raises(ValueError):
            replace(report, **update)
    failure = wire.LeaseFailureReportV2(lease.worker_key_id, lease.sha256, lease.attempt_id, "CHILD_STOPPED",
                                        -9, 15.5).signed(SEEDS["worker"])
    for update in (dict(exit_code=0), dict(exit_code=75), dict(exit_code=True), dict(reported_monotonic_s=-1)):
        with pytest.raises(ValueError):
            replace(failure, **update)
    for record in (report, failure):
        roundtrip(record).require_for(lease, golden.worker)
        with pytest.raises(ValueError):
            record.signed(SEEDS["controller"]).require_for(lease, golden.controller)
        with pytest.raises(ValueError):
            record.require_for(lease, golden.controller)
        with pytest.raises(ValueError):
            replace(record, reason="other").require_for(lease, golden.worker)
        for update in (dict(worker_key_id="other"), dict(lease_sha256=DIGEST), dict(attempt_id="other")):
            with pytest.raises(ValueError):
                replace(record, **update).signed(SEEDS["worker"]).require_for(lease, golden.worker)


def test_public_status_has_only_aggregate_fields(golden):
    status = golden.status
    for key in ("private_ip", "path", "worker_key_id", "token"):
        with pytest.raises(ValueError):
            wire.PublicCampaignStatusSnapshot.parse(asdict(status) | {key: "private"})
    for key in ("10.0.0.1", "/storage_pool", "secret", "fed-host"):
        with pytest.raises(ValueError):
            replace(status, active_hardware_class_counts={key: 1})
    for update in (dict(schema_version="v1"), dict(campaign_id="192.168.0.1"), dict(eta_low_s=721),
                   dict(freshness_sla_s=0), dict(verified_cells=85), dict(reencoded_cells=73),
                   dict(completed_cells=181), dict(active_hardware_class_counts={"sm_120": True})):
        with pytest.raises(ValueError):
            replace(status, **update)
    assert not replace(status, completed_cells=90).authentic(golden.controller)
