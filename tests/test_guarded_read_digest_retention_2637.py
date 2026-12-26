"""Pin the guarded-read digest retentions of prismaquant#2637."""
from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CENSUS = REPO / "docs/audits/digest_site_census_pq1301_2026-10-04.json"
SOURCE_COMMIT = "30b6231df000726beda55fb6706e641a5cb2ccb0"
GENERATED = "2026-10-09"
REVALIDATED_COMMIT = "914bf79807120fa60f433714e95cffd44b917d92"

# Keep the #2540 snapshot immutable. A separately reviewed integration snapshot
# admits main's surrounding refactors, not arbitrary changes to callers/owners.
# All six retained raw-hashlib calls are unchanged. The new file-range/JSON
# recipes still own none of their acquisition or BLAKE2b result contracts.
# Each identity is (Git blob, SHA-256); no historical Git objects are needed.
MANIFEST_SOURCE_BLOBS = {
    "prismaquant/perturbed_x_cache.py": (
        "55ee7e847de5c97dca65ed7a2c8727b297d5c479",
        "cebc40e00f04a9f411e5d8fb027adfef4f6011e8541b2acb19bdf36f496f5391",
    ),
    "prismaquant/digests.py": (
        "a2f8936b77a09eda702bd704c40ea3d6970ff1ef",
        "1cde1f0edd7b210beb5ff67b8efef6d06d05ae6008c84550b7b0db00a28be9b6",
    ),
    "prismaquant/tensor_digests.py": (
        "5c364c5d7c8fadf78ad9917668e72e1262546278",
        "98406374a7859e9a1b9e490671432372ad5dbe84a7a58c2b3c34377125af2037",
    ),
    "prismaquant/tessera_census_cache.py": (
        "a7e64371421c65c16b3c587c8034b5a15336963e",
        "3914f446032630aeb20dd5517c1875f4453d7a024d7a820c7e6e483e2f958e7c",
    ),
}
# Reviewed native-migration pins, not refreshed historical evidence:
# perturbed_x_cache: native lifecycle migration in 02c35277f and filename owner
# extraction in ab18816fd; retained guarded-read scopes remain checked below.
# afd626d6d adds staged object offsets in the two read scopes, preserving their
# raw SHA-256 calls and digest comparisons against the logical entry bytes.
# digests: bounded chunks_sha256hex owner supports the native byte writer.
# The diagnostic JSON profile does not change the guarded-read recipes.
# tensor_digests: the additive retained token owner route from 58a2db300.
# PQ #3040 adds JSON profiles, unframed SHA-256, and a tensor payload view.
# PQ #3031/#3033/#3036 add five JSON profiles; no guarded caller changes.
# The six guarded callers still own their read, write, and seed contracts.
# perturbed_x_cache, PQ #3421: the unreachable landing wait, ram branches and
# declared_size are deleted; the five retained raw-hashlib calls are unchanged.
# G3 re-review against main f6c99e8ed: the six SCOPES/IDS and their raw
# hashlib calls are identical; no retained site was deleted or archived.
# Reproducer and per-site evidence: flux-migration/pq-tessera/evidence/p4-gfix/.
# Future changed pins require a per-file --reason and print the source diff.
# perturbed_x_cache, PQ #5489: replaces _VerifiedBufferReader with shared
# MemoryViewReader and routes _direct_io_alignment through descriptor_statx;
# the five retained raw-hashlib scopes and read/write/seed contracts are unchanged.
# perturbed_x_cache, PQ #5602 Order 3: adds T=2 FP32 two-term activation replay
# hooks in _activation_qdq / PerturbedActivationCache; the five retained
# raw-hashlib scopes and read/write/seed contracts are unchanged.
# In #5757 the serializer and verified reader feed the same bytes to IncrementalSha256.
# In #5761 only the aligned buffer changes owner. The guarded digest functions match the base.
# In #5764 the served activation switch moves. The three guarded functions match the base.
# In #5794 the render-score readers move here. The three guarded functions match the base.
# In #2010 digests.py adds SOURCE_SLICE_BLOCK_BYTES and slice-hashing helpers; all six guarded callers are unchanged.
# In #5827 recipe ownership changes. The guarded digest functions match the base.
# R9 checks render shapes before replay. The guarded digest functions are unchanged.
# In #5946 the cotangent scratch accepts an RDMA tier, leaves O_DIRECT on EINVAL and releases each direct-I/O view
# on a raise. The guarded functions match the base.
# In #5759 eight dead private re-exports leave the import block. The guarded functions match the base.
# In #2541/#1301 digests.py adds two strict JSON profiles and blake2b_16_hex; all guarded callers are unchanged.
# In #6302 the scratch roots share one mount lookup, the Stage B spill root accepts a tier declared rdma, and the
# scratch tier grammar and the store's I/O mode move here. The guarded functions match the base.
# #6302 R2: a scratch root is matched by the mount ID of its open directory, and the store states the bytes of one
# aligned buffer. The guarded functions match the base.
# #6312 item 7: a scratch file is held to the mount ID that the check of its root read. The guarded functions
# match the base.
# #6312: the check of a scratch root returns that mount ID, and the file takes it as a value. The guarded functions
# match the base.
# #6514: _require_scratch_root, _mount, and _nfs_over_rdma delegate to mount_facts. The guarded functions match the base.
# #6433 Page advice uses durable=False after the file sync. Working entries defer the directory sync until checkpoint publication. All guarded digest functions match the base.
# #6514: digests.py adds bytes_sha512digest; all guarded callers are unchanged.
CURRENT_SOURCE_BLOBS = {'prismaquant/activation_cache_io.py': ('a953acf0c27eaf4a125e9a2d37b82162d1ebd9b5',
                                        '389f18ee607471274330f06f7a56fe2be1419c2782999aa26c504352ca8e992d'),
 'prismaquant/perturbed_x_cache.py': ('f897f90ac55f8b9777800855020b0e5ea1201313',
                                      'fcbf505623caaf3394c8d33bf7355fe77a4751e7cfe67d3314f049d3b11e069e'),
 'prismaquant/digests.py': ('54b142f948b38af2c03ba0613584fac94f7c1c25',
                            '59600608d153f2dc31f2f9caf9fa83d682ac2d5990f0aa9a45c01ec98acb3a4d'),
 'prismaquant/tensor_digests.py': ('9f9d37ddda938868f2a71ea33b4ea1b8f1596f09',
                                   '4535fa85e1665d2186996f8e258c6491f319abaedc97d5679a1663abed8ec0c1'),
 'prismaquant/tessera_census_cache.py': ('2f8143e6af37a0c49ec223b14873cdbdc8f9d44d',
                                         '7ba5d7ba64fb617910fdaa16ee1923189454b5b26d9c198abd13cbef0414c143')}

# The original producer test is archived, not runnable current coverage. Keep its
# historical evidence string below and check the active calibration-hash oracle.
CURRENT_REFERENCES = {
    "tests/test_sample_parallel_probe.py::test_prepare_artifact_binds_every_local_slice":
        "tests/test_tensor_digests_1384.py::test_calibration_data_hash_keeps_its_value",
}

SCOPES = {
    "prismaquant/perturbed_x_cache.py": [
        "_read_exact_entry",
        "_seed_from",
        "calibration_data_hash",
    ],
}

# The source coordinates belong to the #2540 snapshot, not the historical census.
IDS = {
    "hashlib:prismaquant/perturbed_x_cache.py::SerializedEntryDigest.__init__@207:21": (
        "write-sink",
        "tests/test_exact_activation_entry_read_amplification.py::test_write_hashes_the_serialized_bytes_without_rereading_the_entry",
    ),
    "hashlib:prismaquant/perturbed_x_cache.py::_read_exact_entry@2117:14": (
        "guarded-read",
        "tests/test_exact_activation_entry_read_amplification.py::test_prefetch_reads_each_entry_once",
    ),
    "hashlib:prismaquant/tessera_census_cache.py::_verify_dense_blob@245:13": (
        "consumed-size",
        "tests/test_tessera_census_cache.py::test_same_size_changed_blob_refuses_at_export_intake_or_under_hash_blobs",
    ),
    "hashlib:prismaquant/perturbed_x_cache.py::_seed_from@2405:13": (
        "scientific-seed",
        "tests/test_perturbed_x_cache.py::test_perturbed_cache_shares_row_subsample_for_fused_siblings",
    ),
    "hashlib:prismaquant/perturbed_x_cache.py::calibration_data_hash@2375:8": (
        "scientific-seed",
        "tests/test_sample_parallel_probe.py::test_prepare_artifact_binds_every_local_slice",
    ),
    "hashlib:prismaquant/perturbed_x_cache.py::load_verified_activation_cache_entry@903:17": (
        "guarded-read",
        "tests/test_verified_capture_load.py::test_large_tensor_uses_readinto_and_releases_buffer_before_return",
    ),
}


def _scope_node(tree: ast.Module, scope: str) -> ast.AST:
    node = tree
    for part in scope.split("."):
        node = next((child for child in node.body
                     if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                     and child.name == part), None)
        assert node is not None, f"scope is missing: {scope}"
    return node


def _uses_raw_hashlib(node: ast.AST) -> bool:
    return any(isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute)
               and isinstance(child.func.value, ast.Name) and child.func.value.id == "hashlib"
               for child in ast.walk(node))


def _read_refresh(census: Path) -> dict:
    return json.loads(census.read_text())["refresh_2540"]


def _manifest_calls(refresh: dict, repo: Path = REPO) -> dict[str, dict]:
    assert refresh["schema"] == "prismaquant.digest-census-refresh.v1"
    assert refresh["issue"] == "prismaquant#2540"
    # A pinned provenance date is not a wall-clock expiry. Content identities below
    # establish freshness without requiring historical git objects in a checkout.
    assert refresh["source_commit"] == SOURCE_COMMIT, "wrong manifest source"
    assert refresh["generated"] == GENERATED, "wrong manifest generation"
    revalidation = refresh["verification"]["guarded_read_retention_2637"]["merge_revalidation"]
    assert revalidation["source_commit"] == REVALIDATED_COMMIT, "wrong revalidation source"
    assert revalidation["source_identity_reference"] == (
        "tests/test_guarded_read_digest_retention_2637.py::CURRENT_SOURCE_BLOBS"
    )
    assert revalidation["active_calibration_reference"] == next(iter(CURRENT_REFERENCES.values()))
    for rel, frozen_identity in MANIFEST_SOURCE_BLOBS.items():
        identity = refresh["source_blobs"][rel]
        assert identity["mode"] == "100644", rel
        assert (identity["git_blob"], identity["sha256"]) == frozen_identity, rel
        if rel in refresh["owner_contracts"]:
            assert refresh["owner_contracts"][rel]["source_blob"] == identity["git_blob"], rel

    for rel in MANIFEST_SOURCE_BLOBS.keys() | CURRENT_SOURCE_BLOBS.keys():
        path = repo / rel
        assert not path.is_symlink(), rel
        raw = path.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()
        assert (blob, hashlib.sha256(raw).hexdigest()) == CURRENT_SOURCE_BLOBS[rel], (
            f"stale manifest source: {rel}"
        )

    calls = refresh["calls"]
    indexed = {row["id"]: row for row in calls}
    assert len(indexed) == len(calls), "duplicate manifest call"
    for call_id in IDS:
        row = indexed[call_id]
        assert row["source_blob"] == refresh["source_blobs"][row["file"]]["git_blob"]
        assert row["id"] == f"hashlib:{row['file']}::{row['scope']}@{row['line']}:{row['column']}"
    return indexed


@pytest.fixture(scope="module")
def census_refresh() -> str:
    return json.dumps(_read_refresh(CENSUS))


@pytest.fixture(scope="module")
def retained_rows(census_refresh) -> str:
    indexed = _manifest_calls(json.loads(census_refresh))
    return json.dumps({call_id: indexed[call_id] for call_id in IDS})


def _assert_retention(row: dict) -> None:
    call_id = row["id"]
    kind, reference = IDS[call_id]
    assert row["disposition"] == "retain", call_id
    assert row["eligible"] is False, call_id
    assert row["cohort"] is None, call_id
    assert row["disposition_reason"], call_id
    evidence = row["retention_evidence"]
    assert evidence, call_id
    assert evidence["kind"] == kind, call_id
    assert evidence["reference"] == reference, call_id
    assert evidence["source_blob"] == row["source_blob"], call_id
    assert evidence["manifest"] == "refresh_2540", call_id
    assert evidence["source_commit"] == SOURCE_COMMIT, call_id


def test_retained_sites_keep_raw_hashlib(retained_rows):
    """A retained site still hashes with raw hashlib in its recorded scope."""
    for rel, scopes in SCOPES.items():
        tree = ast.parse((REPO / rel).read_text())
        for scope in scopes:
            assert _uses_raw_hashlib(_scope_node(tree, scope)), rel + "::" + scope


def test_moved_activation_scopes_use_the_incremental_digest():
    tree = ast.parse((REPO / "prismaquant/activation_cache_io.py").read_text())
    for scope in ("SerializedEntryDigest.__init__", "load_verified_activation_cache_entry"):
        node = _scope_node(tree, scope)
        assert any(isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                   and call.func.id == "IncrementalSha256" for call in ast.walk(node))
        assert not _uses_raw_hashlib(node)


def test_manifest_records_no_exact_owner(retained_rows):
    """The fresh manifest names no owner route for any retained site."""
    indexed = json.loads(retained_rows)
    for call_id in IDS:
        row = indexed[call_id]
        assert row["owner"]["route"] is None, call_id
        assert row["owner"]["gap"], call_id


def test_manifest_keeps_gap_dispositions(census_refresh, retained_rows):
    """The #2540 snapshot records all six no-owner decisions as retentions, not gaps."""
    indexed = json.loads(retained_rows)
    for call_id in IDS:
        _assert_retention(indexed[call_id])
        reference = IDS[call_id][1]
        rel, test_scope = CURRENT_REFERENCES.get(reference, reference).split("::")
        _scope_node(ast.parse((REPO / rel).read_text()), test_scope)
    refresh = json.loads(census_refresh)
    cohorts = refresh["contract_cohorts"]
    assert not set(IDS).intersection(call for cohort in cohorts for call in cohort["calls"])
    assert refresh["summary"]["eligible_cohorts"] == len(cohorts)
    dispositions = Counter(row["disposition"] for row in refresh["calls"])
    assert refresh["summary"]["calls_by_disposition"] == dict(dispositions)


@pytest.mark.parametrize("field,value", [
    ("source_commit", "0" * 40),
    ("generated", "1900-01-01"),
    ("schema", "obsolete"),
    ("issue", "prismaquant#1301"),
])
def test_manifest_refuses_wrong_provenance(census_refresh, field, value):
    refresh = json.loads(census_refresh)
    refresh[field] = value
    with pytest.raises(AssertionError):
        _manifest_calls(refresh)


def test_manifest_refuses_missing_refresh(tmp_path):
    census = tmp_path / "census.json"
    with pytest.raises(FileNotFoundError):
        _read_refresh(census)
    census.write_text("{}")
    with pytest.raises(KeyError, match="refresh_2540"):
        _read_refresh(census)


@pytest.mark.parametrize("rel", MANIFEST_SOURCE_BLOBS)
@pytest.mark.parametrize("field,value", [
    ("git_blob", "0" * 40),
    ("sha256", "0" * 64),
    ("mode", "100755"),
])
def test_manifest_refuses_rewritten_snapshot_identity(census_refresh, rel, field, value):
    refresh = json.loads(census_refresh)
    refresh["source_blobs"][rel][field] = value
    with pytest.raises(AssertionError):
        _manifest_calls(refresh)


@pytest.mark.parametrize("missing", [False, True])
def test_manifest_requires_reviewed_integration_source(census_refresh, missing):
    refresh = json.loads(census_refresh)
    retention = refresh["verification"]["guarded_read_retention_2637"]
    if missing:
        del retention["merge_revalidation"]
    else:
        retention["merge_revalidation"]["source_commit"] = "0" * 40
    with pytest.raises(KeyError if missing else AssertionError):
        _manifest_calls(refresh)


@pytest.mark.parametrize("changed", CURRENT_SOURCE_BLOBS)
def test_manifest_refuses_stale_caller_or_owner(tmp_path, census_refresh, changed):
    # No .git directory or historical commit is needed, even in a transported tree.
    for rel in CURRENT_SOURCE_BLOBS:
        destination = tmp_path / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((REPO / rel).read_bytes())
    refresh = json.loads(census_refresh)
    _manifest_calls(refresh, tmp_path)
    with (tmp_path / changed).open("ab") as stream:
        stream.write(b"\n")  # Leaves every raw-hashlib scope present.
    with pytest.raises(AssertionError, match="stale manifest source"):
        _manifest_calls(refresh, tmp_path)


@pytest.mark.parametrize("call_id", IDS)
@pytest.mark.parametrize("field,value", [
    ("disposition", "add-exact-owner-recipe"),
    ("eligible", True),
    ("cohort", "obsolete-singleton"),
    ("retention_evidence", None),
])
def test_retention_pin_rejects_recipe_gaps(retained_rows, call_id, field, value):
    row = json.loads(retained_rows)[call_id]
    row[field] = value
    with pytest.raises(AssertionError):
        _assert_retention(row)


@pytest.mark.parametrize("field,value", [
    ("kind", "unqualified"),
    ("reference", ""),
    ("source_blob", "0" * 40),
    ("manifest", "historical"),
    ("source_commit", "0" * 40),
])
def test_retention_pin_rejects_unbound_evidence(retained_rows, field, value):
    row = json.loads(retained_rows)[next(iter(IDS))]
    row["retention_evidence"][field] = value
    with pytest.raises(AssertionError):
        _assert_retention(row)

