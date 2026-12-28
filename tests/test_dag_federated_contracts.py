"""CPU contracts. Each of up to four xdist workers needs one core and 256 MiB. Two threads race one cell."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
import json
import sqlite3
from threading import Barrier

import pytest

from prismaquant import dag_federated_contracts as dag
from prismaquant.dag_federated_contracts import (
    AcceptanceMode, CampaignTrustPolicy, DagModelFamily, FederatedDagStage as Stage,
    ModeACellState as Decision, VolunteerCellState, VolunteerEventKind as Event, VolunteerRoute,
)
from prismaquant.digests import bytes_sha256hex

CANDIDATE, TRUSTED, CLASS = "a" * 64, "b" * 64, "c" * 64


def test_mode_b_requires_operator_and_exact_hardware_class_parity():
    assert dag.validate_acceptance_mode() is AcceptanceMode.MODE_A_TRUSTED_REENCODE
    mode = AcceptanceMode.MODE_B_QUORUM_DISABLED
    receipt = dag.HardwareParityReceipt("d" * 64, CLASS, 10, 0)
    proof = dict(operator_signed_override=True, hardware_class_sha256=CLASS, parity_receipt=receipt)
    assert dag.validate_acceptance_mode(mode, **proof) is mode
    for change in (dict(operator_signed_override=False), dict(parity_receipt=None),
                   dict(hardware_class_sha256=TRUSTED), dict(parity_receipt=replace(receipt, compared_cells=0)),
                   dict(parity_receipt=replace(receipt, mismatched_cells=1))):
        with pytest.raises(ValueError):
            dag.validate_acceptance_mode(mode, **(proof | change))


@pytest.mark.parametrize("wire,guard,row,tolerance,start,expected,end,bound", [
    (CANDIDATE, True, None, None, 0, Decision.BIND_EXISTING_B2, 0, CANDIDATE),
    (TRUSTED, True, None, None, 0, Decision.REQUIRE_TRUSTED_B2_RESCORE, 0, None),
    (TRUSTED, True, TRUSTED, True, 1, Decision.BIND_RESCORED_TRUSTED_B2, 1, TRUSTED),
    (TRUSTED, True, TRUSTED, False, 1, Decision.TRIGGER_BOUNDED_RESOLVE, 2, None),
    (TRUSTED, True, TRUSTED, False, 2, Decision.ESCALATE_FULL_TRUSTED_ENCODE, 2, None),
    (CANDIDATE, False, None, None, 0, Decision.TRIGGER_BOUNDED_RESOLVE, 1, None),
    (TRUSTED, False, None, None, 2, Decision.ESCALATE_FULL_TRUSTED_ENCODE, 2, None),
    (TRUSTED, False, TRUSTED, True, 3, Decision.ESCALATE_FULL_TRUSTED_ENCODE, 3, None),
])
def test_mode_a_cell(wire, guard, row, tolerance, start, expected, end, bound):
    result = dag.resolve_mode_a_cell(CANDIDATE, wire, trusted_guard_passed=guard, resolve_round=start,
                                     max_resolve_rounds=2, b2_row_wire_sha256=row,
                                     assignment_within_tolerance=tolerance)
    assert (result.state, result.resolve_round, result.bound_wire_sha256) == (expected, end, bound)


def test_b2_wire_pin_never_accepts_stale_or_absent_evidence():
    dag.verify_b2_digest_pin(TRUSTED, TRUSTED)
    for row, wire in ((CANDIDATE, TRUSTED), ("", ""), ("z" * 64, "z" * 64)):
        with pytest.raises(ValueError, match="wire_sha256"):
            dag.verify_b2_digest_pin(row, wire)
    for wire, row in ((TRUSTED, CANDIDATE), (CANDIDATE, TRUSTED)):
        with pytest.raises(ValueError, match="wire_sha256"):
            dag.resolve_mode_a_cell(CANDIDATE, wire, trusted_guard_passed=True, b2_row_wire_sha256=row,
                                    assignment_within_tolerance=True, resolve_round=0, max_resolve_rounds=1)


def test_dsv41_cell_digest_survives_winner_only_repack(tmp_path):
    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import save_file

    leaf = "layers.2.ffn.experts.4.w1"
    winner = f"{leaf}|URTQ1_KA3_M0000."
    tensors = {}
    for rate in range(1, 7):
        prefix = f"{leaf}|URTQ1_KA{rate}_M0000."
        tensors[prefix + "ext.trellis"] = np.arange(16 * rate, dtype=np.int16).reshape(1, 1, -1)
        tensors[prefix + "urtq1"] = np.array(0x31515455, dtype=np.int32)
        tensors[prefix + "su"] = np.ones(16, dtype=np.float16)
        tensors[prefix + "sv"] = np.zeros(16, dtype=np.float16)

    def extract(path, contents):
        save_file(contents, path)
        with safe_open(path, framework="np") as source:
            assert len(source.keys()) == len(contents)
            planes = []
            for key in sorted(source.keys()):
                if key.startswith(winner):
                    value = source.get_tensor(key)
                    planes.append(dag.Dsv41CellPlane(key, source.get_slice(key).get_dtype(), value.shape, value.tobytes()))
            return planes

    multi = extract(tmp_path / "six.safetensors", tensors)
    single = extract(tmp_path / "one.safetensors", {k: v for k, v in tensors.items() if k.startswith(winner)})
    digest = dag.compute_dsv41_cell_wire_sha256(multi)
    assert digest == dag.compute_dsv41_cell_wire_sha256(single[::-1])
    first, *rest = single
    for change in (dict(dtype="U16"), dict(shape=(48,)), dict(data=b"x" * len(first.data))):
        assert dag.compute_dsv41_cell_wire_sha256([replace(first, **change), *rest]) != digest
    for invalid in (rest, [*single, first], [*rest, rest[0]],
                    [replace(first, name=first.name.replace("KA3", "KA4")), *rest]):
        with pytest.raises(ValueError):
            dag.compute_dsv41_cell_wire_sha256(invalid)
    for change in (dict(name=""), dict(dtype=" "), dict(shape=()), dict(shape=(True,)), dict(shape=(0,)),
                   dict(shape=(-1,)), dict(data=bytearray(first.data))):
        with pytest.raises(ValueError):
            replace(first, **change)


def test_stage8_rebind_requires_a_matching_binding_for_every_cell_in_the_file():
    cells = {"a": CANDIDATE, "b": TRUSTED}
    existing = dag.ModeACellDecision(Decision.BIND_EXISTING_B2, 0, CANDIDATE)
    rescored = dag.ModeACellDecision(Decision.BIND_RESCORED_TRUSTED_B2, 1, TRUSTED)
    decisions = {"a": existing, "b": rescored}
    pin = dict(new_render_file="trusted.safetensors", new_tensors_sha256=CLASS)
    assert dag.verify_dsv41_stage8_render_rebind(cells, decisions, **pin) == {
        "file": "trusted.safetensors", "tensors_sha256": CLASS,
    }
    for state in (Decision.REQUIRE_TRUSTED_B2_RESCORE, Decision.TRIGGER_BOUNDED_RESOLVE,
                  Decision.ESCALATE_FULL_TRUSTED_ENCODE):
        with pytest.raises(ValueError, match="unbound"):
            dag.verify_dsv41_stage8_render_rebind(cells, decisions | {"b": replace(rescored, state=state)}, **pin)
    for bad in ({}, {"b": existing}, {"b": replace(rescored, bound_wire_sha256=None)}):
        with pytest.raises(ValueError):
            dag.verify_dsv41_stage8_render_rebind(cells, {"a": existing} | bad, **pin)
    with pytest.raises(ValueError, match="empty"):
        dag.verify_dsv41_stage8_render_rebind({}, decisions, **pin)


@pytest.mark.parametrize("changes", [
    dict(assignment_within_tolerance=True), dict(b2_row_wire_sha256=TRUSTED),
    dict(b2_row_wire_sha256=TRUSTED, assignment_within_tolerance=1), dict(trusted_guard_passed="yes"),
    dict(resolve_round=-1), dict(max_resolve_rounds=True),
])
def test_mode_a_refuses_ambiguous_state(changes):
    args = dict(trusted_guard_passed=True, resolve_round=0, max_resolve_rounds=1)
    with pytest.raises(ValueError):
        dag.resolve_mode_a_cell(CANDIDATE, TRUSTED, **(args | changes))


def test_export_and_served_gate_require_new_pool_and_manifest_even_for_identical_wires():
    seal = dag.TrustedPoolSealContract(candidate_pool_id="public", candidate_manifest_sha256=CANDIDATE,
                                       trusted_pool_id="fleet", trusted_manifest_sha256=TRUSTED,
                                       trusted_pool_sealed=True)
    seal.verify_release_input("fleet", TRUSTED)
    for pool, digest in (("public", TRUSTED), ("fleet", CANDIDATE)):
        with pytest.raises(ValueError, match="release input"):
            seal.verify_release_input(pool, digest)
    for change in (dict(trusted_pool_id="public"), dict(trusted_manifest_sha256=CANDIDATE),
                   dict(trusted_pool_sealed=False)):
        with pytest.raises(ValueError, match="new sealed"):
            replace(seal, **change)


ORDER = (
    Stage.TRUSTED_CAPTURE_AND_QUALIFICATION, Stage.TRUSTED_DEPTH_PILOTS_AND_PARITY,
    Stage.TRUSTED_EXPERT_INPUT_PREP, Stage.FEDERATED_CANDIDATE_COLLECTION,
    Stage.SCHEDULED_TRUSTED_VERIFICATION, Stage.CANDIDATE_POOL_SEAL, Stage.TRUSTED_RENDER_B2_AND_SOLVE,
    Stage.MODE_A_TRUSTED_REENCODE_AND_SEAL, Stage.TRUSTED_EXPORT_SERVED_GATE_AND_PUBLISH,
)


@pytest.mark.parametrize("profile,family", [
    ("qwen4_exp", DagModelFamily.QWEN4_WIRE_CATALOG), ("deepseek_v41", DagModelFamily.DSV41_UNIT_JSON),
])
def test_both_model_families_require_every_stage_and_edge(profile, family):
    assert dag.MODEL_FAMILY_BY_PROFILE[profile] is family
    dag.validate_dag_stage_order(family, ORDER)
    dependencies = {stage: ORDER[max(0, i - 1):i] for i, stage in enumerate(ORDER)}
    dag.validate_dag_stage_order(family, dependencies)
    for a, b in ((1, 3), (1, 5), (4, 5), (7, 8)):
        invalid = list(ORDER)
        invalid[a], invalid[b] = invalid[b], invalid[a]
        with pytest.raises(ValueError, match="stage order"):
            dag.validate_dag_stage_order(family, invalid)
    for invalid in (ORDER[:7], ORDER + ORDER[-1:], dependencies | {ORDER[2]: (ORDER[0],)},
                    dependencies | {ORDER[-1]: (ORDER[6],)}, dependencies | {ORDER[3]: (ORDER[2], ORDER[5])}):
        with pytest.raises(ValueError):
            dag.validate_dag_stage_order(family, invalid)


@pytest.mark.parametrize("rejected", [True, False])
def test_collect_and_independently_verify_every_wire_including_rejections(rejected):
    cell = dag.CandidateCellRecord("layers.2.ffn.experts.4.w1", 1.5, "worker-key", CANDIDATE, 41, "obj/4", rejected)
    assert cell.state == "CANDIDATE_COLLECTED"
    assert dag.CandidateCellRecord(**json.loads(json.dumps(asdict(cell)))) == cell
    assert asdict(cell)["worker_key_id"] == "worker-key"
    assert {"host", "memory", "cgroup_peak_bytes"}.isdisjoint(asdict(cell))
    for change in (dict(wire_sha256=""), dict(byte_size=0), dict(byte_size=True), dict(wire_path_or_ref=" "),
                   dict(wire_path_or_ref=None), dict(rate=1.0), dict(state="ACCEPTED")):
        with pytest.raises(ValueError):
            replace(cell, **change)
    observations = dict(observed_wire_sha256=CANDIDATE, observed_byte_size=41, trusted_guard_rejected=rejected)
    dag.verify_rejection_payload_contract(cell, **observations)
    for change in (dict(observed_wire_sha256=TRUSTED), dict(observed_byte_size=40),
                   dict(trusted_guard_rejected=not rejected)):
        with pytest.raises(ValueError):
            dag.verify_rejection_payload_contract(cell, **(observations | change))


@pytest.mark.parametrize("failure", [
    Event.POLL_FAILURE, Event.RELEASE_FAILURE, Event.EXPLICIT_FAILURE,
    Event.COMMIT_FAILURE, Event.VERIFICATION_REJECTED,
])
def test_no_volunteer_event_fails_a_node_or_charges_a_yield(failure):
    state = VolunteerCellState()
    for count in (1, 2, 3):
        assert dag.handle_volunteer_event(state, Event.HOST_YIELD, max_non_yield_failures=3) == state
        state = dag.handle_volunteer_event(state, failure, max_non_yield_failures=3)
        state = VolunteerCellState(**json.loads(json.dumps(asdict(state))))
        assert state.non_yield_failure_count == count
        assert state.route is (VolunteerRoute.REQUEUE if count < 3 else VolunteerRoute.ROUTE_TRUSTED_FLUX_FALLBACK)
    assert dag.handle_volunteer_event(state, Event.HOST_YIELD, max_non_yield_failures=3) == state
    assert set(VolunteerRoute) == {"REQUEUE", "ROUTE_TRUSTED_FLUX_FALLBACK"}


def test_one_logical_winner_across_volunteer_and_flux_transactions(tmp_path):
    ledger = tmp_path / "claims.db"
    with closing(sqlite3.connect(ledger, isolation_level=None)) as db:
        db.executescript("CREATE TABLE cells (id TEXT PRIMARY KEY, winner TEXT); INSERT INTO cells VALUES ('x', NULL);")
        ready = Barrier(2, timeout=30)

        def attempt(name):
            with closing(sqlite3.connect(ledger, isolation_level=None, timeout=30)) as connection:
                def claim(cell, owner):
                    return connection.execute("UPDATE cells SET winner=? WHERE id=? AND winner IS NULL",
                                              (owner, cell)).rowcount
                ready.wait()
                won = dag.commit_logical_cell_winner("x", name, trusted_verification_passed=True, claim_if_unset=claim)
                assert not dag.commit_logical_cell_winner("x", name, trusted_verification_passed=True, claim_if_unset=claim)
                return name, won

        with ThreadPoolExecutor(max_workers=2) as workers:
            results = dict(workers.map(attempt, ("volunteer", "flux")))
        winner, = db.execute("SELECT winner FROM cells WHERE id='x'").fetchone()
        assert winner in results and results == {name: name == winner for name in ("volunteer", "flux")}


@pytest.mark.parametrize("failure", [Event.VERIFICATION_REJECTED, Event.POLL_FAILURE])
def test_only_the_verified_owner_can_release_a_failed_claim_for_trusted_fallback(tmp_path, failure):
    ledger = tmp_path / "claims.db"
    with closing(sqlite3.connect(ledger)) as db, closing(sqlite3.connect(ledger)) as reader:
        db.executescript("CREATE TABLE cells (id TEXT PRIMARY KEY, winner TEXT, failures INTEGER, route TEXT);"
                         "INSERT INTO cells VALUES ('x', NULL, 0, 'REQUEUE');")

        def row():
            return reader.execute("SELECT winner, failures, route FROM cells WHERE id='x'").fetchone()

        def claim(cell, owner):
            with db:
                return db.execute("UPDATE cells SET winner=? WHERE id=? AND winner IS NULL", (owner, cell)).rowcount

        def release(cell, owner, state):
            with db:
                return db.execute("UPDATE cells SET winner=NULL, failures=?, route=? WHERE id=? AND winner=?",
                                  (state.non_yield_failure_count, state.route, cell, owner)).rowcount

        for verdict in (False, 1):
            with pytest.raises(ValueError, match="verification"):
                dag.commit_logical_cell_winner("x", "old", trusted_verification_passed=verdict, claim_if_unset=claim)
        assert row() == (None, 0, "REQUEUE")
        assert dag.commit_logical_cell_winner("x", "old", trusted_verification_passed=True, claim_if_unset=claim)
        assert row() == ("old", 0, "REQUEUE")
        options = dict(max_non_yield_failures=1, release_if_owner=release)
        fallback = VolunteerCellState(1, VolunteerRoute.ROUTE_TRUSTED_FLUX_FALLBACK)
        assert dag.release_logical_cell_winner_on_failure(
            "x", "old", VolunteerCellState(), failure, **options) == (True, fallback)
        assert row() == (None, 1, "ROUTE_TRUSTED_FLUX_FALLBACK")
        assert dag.commit_logical_cell_winner("x", "flux", trusted_verification_passed=True, claim_if_unset=claim)
        assert dag.release_logical_cell_winner_on_failure(
            "x", "old", fallback, failure, **options) == (False, replace(fallback, non_yield_failure_count=2))
        assert row() == ("flux", 1, "ROUTE_TRUSTED_FLUX_FALLBACK")


TIB = 1 << 40
POOL = dag.PoolStorageSnapshot(
    pool_name="storage_pool", pool_total_bytes=424 * TIB // 10, pool_used_bytes=306 * TIB // 10,
    ops_reserve_bytes=2 * TIB, dataset_quota_bytes=8 * TIB, dataset_used_bytes=0,
    fs_total_bytes=16 * TIB, fs_used_bytes=6 * TIB, outstanding_unmaterialized_claims_bytes=0,
)


def test_dl380g10_physical_pool_owns_the_ops_reserve():
    # The rounded 42.4 and 30.6 TiB readings give 6.712 and 4.712 TiB.
    assert dag.compute_admissible_bytes(replace(POOL, ops_reserve_bytes=0)) == 7_379_922_045_632
    assert dag.compute_admissible_bytes(POOL) == 5_180_898_790_080


def test_quota_filesystem_and_unmaterialized_claims_can_each_limit_admission():
    with pytest.raises(ValueError, match="set an explicit ZFS quota"):
        replace(POOL, dataset_quota_bytes=0)
    snapshot = replace(POOL, dataset_quota_bytes=2000, dataset_used_bytes=1000,
                       outstanding_unmaterialized_claims_bytes=80)
    assert dag.compute_admissible_bytes(snapshot) == 920
    assert dag.compute_admissible_bytes(replace(snapshot, fs_total_bytes=1000, fs_used_bytes=700)) == 100
    assert dag.compute_admissible_bytes(replace(snapshot, dataset_used_bytes=1950)) == 0
    assert dag.compute_admissible_bytes(replace(snapshot, ops_reserve_bytes=7 * TIB)) == 0


def test_large_storage_counters_never_round_up_to_a_float_boundary():
    huge = 10**18 + 99
    snapshot = replace(POOL, pool_total_bytes=huge, fs_total_bytes=huge, dataset_quota_bytes=huge,
                       pool_used_bytes=0, fs_used_bytes=0, ops_reserve_bytes=0)
    assert dag.compute_admissible_bytes(snapshot) == 880_000_000_000_000_087
    assert dag.compute_admissible_bytes(replace(snapshot, ceiling_fraction=0.5)) == 500_000_000_000_000_049
    for change in (dict(ceiling_fraction=0.89), dict(ops_reserve_bytes=-1),
                   dict(outstanding_unmaterialized_claims_bytes=-1), dict(dataset_used_bytes=False)):
        with pytest.raises(ValueError):
            replace(snapshot, **change)


def test_outstanding_claims_have_one_owner_per_pool():
    net = replace(POOL, outstanding_unmaterialized_claims_bytes=300)
    dag.check_single_reservation_accounting(net, ledger_unmaterialized_bytes=300, reconciler_subtraction_bytes=0)
    dag.check_single_reservation_accounting(POOL, ledger_unmaterialized_bytes=300, reconciler_subtraction_bytes=300)
    for snapshot, deduction in ((net, 300), (POOL, 0), (POOL, 200)):
        with pytest.raises(ValueError, match="exactly once"):
            dag.check_single_reservation_accounting(snapshot, ledger_unmaterialized_bytes=300,
                                                    reconciler_subtraction_bytes=deduction)


def test_writer_checks_sync_mount_identity_and_output_claim():
    target = "/storage_pool/pq-campaigns"
    verified = dag.DatasetDurabilityCheck(zfs_sync_property="standard", expected_mount_target=target,
                                          findmnt_target=target, st_dev=21, parent_st_dev=20, output_bytes=41)
    source = "storage_pool/pq-campaigns"
    replace(verified, expected_source_dataset=source, mounted_source_dataset=source)
    for expected, mounted in ((source, None), (None, source), ("", ""), (source, "other/pq-campaigns")):
        with pytest.raises(ValueError):
            replace(verified, expected_source_dataset=expected, mounted_source_dataset=mounted)
    for change in (dict(zfs_sync_property="disabled"), dict(st_dev=20),
                   dict(findmnt_target="/storage_pool"), dict(output_bytes=0)):
        with pytest.raises(ValueError):
            replace(verified, **change)


def test_lifetime_peak_includes_both_pools_and_only_doubles_cold_grams():
    demand = dict(base_weight_bytes=101, base_weight_refcount=2, rolling_gram_bytes=50,
                  cold_expert_gram_bytes=20, candidate_pool_bytes=70, trusted_pool_bytes=30,
                  export_bytes=100, scratch_bytes=10, retry_bytes=12, zfs_overhead_bytes=7)
    assert dag.estimate_campaign_peak_bytes(**demand) == 350
    assert dag.estimate_campaign_peak_bytes(**(demand | dict(cold_expert_gram_bytes=50))) == 380
    for change in (dict(base_weight_refcount=0), dict(cold_expert_gram_bytes=51), dict(retry_bytes=-1)):
        with pytest.raises(ValueError):
            dag.estimate_campaign_peak_bytes(**(demand | change))


def test_public_and_audited_policies_always_use_offline_reviewed_code():
    public = CampaignTrustPolicy.public_default()
    assert not public.allow_repo_py_files and not public.operator_signed_override
    with pytest.raises(ValueError, match="audited source"):
        replace(public, operator_signed_override=True, allow_repo_py_files=True)
    for policy in (public, CampaignTrustPolicy.audited_profile("deepseek_v41"),
                   CampaignTrustPolicy.audited_profile("qwen4_exp")):
        assert policy.offline_only and policy.require_vendored_prompt_encoder and policy.allow_inert_source_py_bytes_only
        assert not (policy.allow_trust_remote_code or policy.allow_pickle_bin or policy.allow_auto_map_json)
        for option in ("allow_trust_remote_code", "allow_pickle_bin", "allow_auto_map_json",
                       "offline_only", "require_vendored_prompt_encoder", "allow_inert_source_py_bytes_only"):
            with pytest.raises(ValueError, match="unsafe"):
                replace(policy, operator_signed_override=True, **{option: not getattr(policy, option)})
    with pytest.raises(ValueError):
        CampaignTrustPolicy.audited_profile("unreviewed")
    assert dag.required_offline_env() == {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


@pytest.mark.parametrize("path", [
    "config.json", "tokenizer_config.json", "processor_config.json",
    "subdir/preprocessor_config.json", "subdir/other.JSON",
])
def test_every_json_document_is_required_and_scanned_at_each_level(path):
    docs = {path: {"settings": [{"auto_map": {"AutoModel": "repo--mod.Cls"}}]}}
    files = ["model.safetensors", "generation_config.json", {"path": path}]
    clean = {"generation_config.json": b'{"version": 1}'}
    policy = CampaignTrustPolicy.public_default()
    assert dag.scan_repo_manifest_for_rce_risks(files, clean | {path: {}}, policy) == ()
    with pytest.raises(ValueError, match="auto_map"):
        dag.scan_repo_manifest_for_rce_risks(files, clean | docs, policy)
    with pytest.raises(ValueError, match="inventory"):
        dag.scan_repo_manifest_for_rce_risks(files, clean, policy)


@pytest.mark.parametrize("document", [
    '{"auto_map":null}', b'{"value": [{"auto_map": {}}]}', {"class": "repo--mod.Cls"},
    {"settings": [{"custom_pipelines": {}}]},
    {"class": ["org/repo--module.Class"]}, '{"v":1,"v":2}', '{"invalid":NaN}', b'{',
])
def test_no_dynamic_class_references_or_ambiguous_json_even_for_audited_profiles(document):
    for policy in (CampaignTrustPolicy.public_default(), CampaignTrustPolicy.audited_profile("qwen4_exp")):
        with pytest.raises(ValueError):
            dag.scan_repo_manifest_for_rce_risks(["other.json"], {"other.json": document}, policy)


def test_tokenizer_versions_are_safe_and_excessive_json_depth_is_a_contract_error():
    policy = CampaignTrustPolicy.public_default()
    docs = {"tokenizer.json": {"tokens": ["qwen--2.5", "llama--3.1"]}}
    assert dag.scan_repo_manifest_for_rce_risks(docs, docs, policy) == ()
    nested = []
    for _ in range(1500):
        nested = [nested]
    for document in (nested, "[" * 129 + "]" * 129, b"[" * 5000 + b"]" * 5000):
        with pytest.raises(ValueError, match="JSON depth"):
            dag.scan_repo_manifest_for_rce_risks(docs, {"tokenizer.json": document}, policy)


@pytest.mark.parametrize("path", [
    "model.py", "tools/nested.PY", "weights/pytorch_model.bin", "x.BIN", "../x",
    "weights/model.pt", "data.pkl", "model.PTH", "model.ckpt",
])
def test_public_manifest_excludes_source_and_pickle_weights(path):
    with pytest.raises(ValueError):
        dag.scan_repo_manifest_for_rce_risks([path], {}, CampaignTrustPolicy.public_default())


def test_deepseek_prompt_encoder_identity_and_inert_export():
    path = "encoding/encoding.py"
    module = "prismaquant.vendored.deepseek_v41.encoding"
    source = b'raise RuntimeError("never execute checkpoint bytes")'
    policy = CampaignTrustPolicy.audited_profile("deepseek_v41")
    pin = dag.VendoredPromptEncoderPin("deepseek_v41", path, bytes_sha256hex(source), module)
    assert dag.scan_repo_manifest_for_rce_risks([path, "model.safetensors"], {}, policy) == (path,)
    observed = dict(policy=policy, upstream_relpath=path, upstream_source=source,
                    vendored_source=source, source_on_import_path=False)
    assert dag.validate_vendored_prompt_encoder_pin(pin, **observed) == module
    for change in (dict(upstream_source=b"changed"), dict(vendored_source=b"changed"),
                   dict(source_on_import_path=True), dict(upstream_relpath="other.py"),
                   dict(policy=CampaignTrustPolicy.public_default())):
        with pytest.raises(ValueError):
            dag.validate_vendored_prompt_encoder_pin(pin, **(observed | change))
    for bad in (path, "encoding.encoding", "prismaquant.vendored", "prismaquant.vendored..encoding",
                "prismaquant.vendored.evil.py", "prismaquant.vendored_extra.encoding"):
        with pytest.raises(ValueError):
            replace(pin, vendored_module_path=bad)
    with pytest.raises(ValueError):
        replace(pin, upstream_relpath="../encoding/encoding.py")
    with pytest.raises(ValueError):
        replace(pin, upstream_sha256="invalid")
    with pytest.raises(ValueError):
        dag.verify_inert_source_py_bytes(CampaignTrustPolicy.public_default(), source,
                                         expected_sha256=pin.upstream_sha256, source_on_import_path=False)
