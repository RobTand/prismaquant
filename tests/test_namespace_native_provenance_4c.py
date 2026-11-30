"""Namespace v2 binds native profile/runtime provenance and refuses the retired PB commit."""
import json

import pytest

from container_admission import ADMISSION, with_admission
from tools.pq_profile_artifact import canonical_json_sha256
from tools import tessera_campaign_container as adapter
from tools import tessera_campaign_namespace as namespace


@pytest.fixture
def provenance():
    return {"tessera_commit": "c" * 40, "native_profile": dict(ADMISSION["profile"]),
            "native_runtime_sha256": "f" * 64, "container_content_sha256": "e" * 64}


@pytest.fixture(scope="module")
def prepare(tmp_path_factory):
    base = tmp_path_factory.mktemp("namespace")
    mount = {"source": str(base), "target": str(base), "readonly": False}
    env = {"TMPDIR": "/old/tmp", "HF_HOME": "/old/hf", "PYTHONPATH": "/workspace"}
    spec = {"container": {"image": "sha256:" + "f" * 64, "content_sha256": "e" * 64,
                          "mounts": [mount]}, "env": env}
    row = {"argv": ["python3", "-m", "tools.tessera_campaign_container", "--spec", json.dumps(spec),
                    "--", "python", "-m", "prismaquant.tessera_campaign", "--out", "/old/cost.pkl",
                    "--cache-dir", "/old/cache", "--checkpoint", "/old/cost.anchors.json",
                    "--model", "/readonly/model", "--units", "/readonly/selection.json"],
           "env": env, "cwd": "/reviewed/checkout", "data_manifest": "/readonly/readset.json",
           "demand": {"cpu": 2, "mem_gb": 8, "gpu": 1}}
    key = canonical_json_sha256(row, where="fixture request")
    evidence = {"path": "/readonly/reconciliation.json", "sha256": "1" * 64}
    reconciliation = {"schema": "prismaquant.tessera_namespace_reconciliation.v1",
                      "requests_sha256": canonical_json_sha256([row], where="fixture roster"),
                      "evidence": evidence, "status": {key: "unfinished"}}
    inputs = json.dumps(dict(requests=[row], selected=[key], reconciliation=reconciliation,
                             expected_evidence=evidence, reviewed_commit="a" * 40,
                             executed_commit="b" * 40, checkout=row["cwd"], root=str(base / "new"),
                             readsets={key: {"path": row["data_manifest"], "sha256": "2" * 64}}))

    def bind(provenance):
        return namespace.prepare_namespace_requests(**json.loads(inputs), provenance=provenance,
                                                    expected_provenance=provenance)
    return bind


def test_the_schema_is_v2_and_the_provenance_keys_are_exact(prepare, provenance):
    assert namespace.SCHEMA == "prismaquant.tessera_campaign_namespace.v2"
    row = prepare(provenance)[0]
    binding = namespace.validate_namespace_request(row)
    assert set(binding["provenance"]) == {"tessera_commit", "container_content_sha256",
                                         "native_profile", "native_runtime_sha256"}
    assert set(binding["provenance"]["native_profile"]) == {"profile", "config_sha256", "r_sha256"}


@pytest.mark.parametrize("scope, removed, replacement", [
    pytest.param(None, "native_profile", {"prismabuild_commit": "d" * 40}, id="retired_key"),
    pytest.param(None, "native_runtime_sha256", {}, id="missing_runtime"),
    pytest.param(None, None, {"extra": "x"}, id="extra_key"),
    pytest.param("native_profile", None, {"uri": "local:///x"}, id="profile_extra"),
    pytest.param("native_profile", "r_sha256", {}, id="profile_missing"),
    pytest.param(None, None, {"native_runtime_sha256": "f" * 63}, id="short_runtime"),
    pytest.param("native_profile", None, {"profile": ""}, id="empty_profile"),
    pytest.param("native_profile", None, {"config_sha256": "G" * 64}, id="not_hex"),
])
def test_malformed_provenance_is_refused(prepare, provenance, scope, removed, replacement):
    target = provenance[scope] if scope else provenance
    if removed:
        del target[removed]
    target.update(replacement)
    with pytest.raises(RuntimeError, match="exact dependency provenance"):
        prepare(provenance)


def test_a_v1_binding_is_refused(prepare, provenance):
    row = prepare(provenance)[0]
    spec = json.loads(row["argv"][4])
    spec["namespace_binding"]["schema"] = "prismaquant.tessera_campaign_namespace.v1"
    row["argv"][4] = json.dumps(spec)
    with pytest.raises(RuntimeError, match="namespace binding is missing or malformed"):
        namespace.validate_namespace_request(row)


def test_the_sealed_native_profile_must_be_the_admitting_launchs(prepare, provenance):
    spec = json.loads(prepare(provenance)[0]["argv"][4])
    adapter.require_namespace_native_profile(spec, ADMISSION)
    other = with_admission(profile={**ADMISSION["profile"], "config_sha256": "9" * 64})
    with pytest.raises(RuntimeError, match="native profile differs from the admitting launch"):
        adapter.require_namespace_native_profile(spec, other)
    adapter.require_namespace_native_profile({}, other)  # a legacy unbound row is not a namespace row
