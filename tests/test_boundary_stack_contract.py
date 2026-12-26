"""A declared native treatment changes only its exact extension residency."""
from functools import cache
import hashlib
import json
import sys

import pytest

from prismaquant import boundary_control as bc
from prismaquant.shipcard import (
    SHIPCARD_RESERVED_BYTES, WEIGHT_CONTENT_MANIFEST_SCHEMA, fill_slot, open_shipcard,
)
from tools import serve_fingerprint as sf


IMAGE = "fixture@sha256:" + "d" * 64


def _artifact_content(artifact):
    digest = bc.digest(artifact)
    return {"model_sha": digest, "weight_content_manifest": {
        "schema": WEIGHT_CONTENT_MANIFEST_SCHEMA, "algorithm": "sha256",
        "files": {"model.safetensors": {"bytes": len(artifact), "sha256": digest}},
    }}


def _binding(artifact="bf16"):
    content = _artifact_content(artifact)
    return {"campaign_id": "paired-test", "artifact_id": bc.artifact_content_id(content),
            "artifact_content": content, "serve_session_id": artifact + "-session",
            "host_boot_id": "boot-1", "model_context_tokens": 70, "prompt_tokens": [6],
            "prompt_token_ids": [[1, 2, 3, 4, 5, 6]], "producer_source_sha256": "c" * 64}


@cache
def _declared_pair_json():
    bindings = {"bf16_control": _binding(), "candidate": _binding("quant")}
    extensions = {"bf16_control": ["sampling.so"],
                  "candidate": ["sampling.so", "trtllm_utils.so"]}
    contract = {"schema": "prismaquant.boundary_stack_contract/1", "image": IMAGE,
                "roles": {role: {"artifact_id": bound["artifact_id"],
                                  "resident_extensions": extensions[role]}
                          for role, bound in bindings.items()}}
    for role, bound in bindings.items():
        manifest = {
            "image": IMAGE, "gpu_name": "GB10", "gpu_uuid": "gpu-1", "gpu_count": 1,
            "driver_version": "595.84", "compute_capability": "12.1",
            "gpu_compute_capabilities": ["12.1"], "package_versions": {"vllm": "pinned"},
            "vllm_compilation_provenance": {"source": "pinned"},
            "resident_extensions": extensions[role], "residency_readable": True,
            "normalized_performance_argv": ["vllm", "serve", "<arm>", "--enforce-eager"],
            "server_process_environment": {"values": {"OMP_NUM_THREADS": "2"}},
            "listener_binding": {"base_url": "http://server", "launch_host": "127.0.0.1",
                                 "launch_port": "8187"},
            "serve_session_id": bound["serve_session_id"],
            "host_identity": {"boot_id": bound["host_boot_id"]},
        }
        manifest["performance_stack_fingerprint"] = sf.performance_stack_fingerprint(manifest)
        bound["serve_fingerprint"] = manifest["performance_stack_fingerprint"]
        bound["paired_stack"] = {"schema": "prismaquant.boundary_stack_binding/1",
                                 "role": role, "contract": contract,
                                 "manifest": manifest}
    return json.dumps(bindings)


@pytest.fixture
def bindings():
    return json.loads(_declared_pair_json())


def _response(_url, body):
    return {"choices": [{"message": {"content": "<think>work</think> answer"}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": min(body["max_tokens"], 12)}}


@cache
def _control_json():
    contract = {"prompts": [{"text": "9²", "stratum": "numeric"}], "seeds": [31, 47],
                "temperature": 1.0, "initial_max_tokens": 8, "max_steps": 5}
    binding = json.loads(_declared_pair_json())["bf16_control"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bc.vqm, "_post_json", _response)
        return json.dumps(bc.measure_control("http://server", "control", contract, binding))


@pytest.fixture
def control(monkeypatch):
    monkeypatch.setattr(bc.vqm, "_post_json", _response)
    return json.loads(_control_json())


def _rehash(binding):
    manifest = binding["paired_stack"]["manifest"]
    manifest["performance_stack_fingerprint"] = sf.performance_stack_fingerprint(manifest)
    binding["serve_fingerprint"] = manifest["performance_stack_fingerprint"]


def test_declared_native_treatment_pairs_with_raw_fingerprints_retained(control, bindings):
    assert bindings["bf16_control"]["serve_fingerprint"] != bindings["candidate"]["serve_fingerprint"]
    candidate = bc.measure_candidate("http://server", "candidate", control, bindings["candidate"])
    decision = bc.decide_no_new_failures(control, candidate)
    assert decision["verdict"] == "accepted"
    assert bc.replay_no_new_failures(decision, control, candidate) == decision
    assert control["schema"] == candidate["schema"] == "prismaquant.boundary_control/2"
    assert control["binding"]["serve_fingerprint"] != candidate["binding"]["serve_fingerprint"]


@pytest.mark.parametrize("field,value", [
    ("image", "other@sha256:" + "e" * 64), ("gpu_name", "other"),
    ("gpu_uuid", "gpu-2"), ("gpu_count", 2), ("driver_version", "other"),
    ("compute_capability", "9.0"), ("gpu_compute_capabilities", ["9.0"]),
    ("package_versions", {"vllm": "other"}),
    ("vllm_compilation_provenance", {"source": "other"}),
    ("normalized_performance_argv", ["vllm", "serve", "<arm>"]),
    ("server_process_environment", {"values": {"OMP_NUM_THREADS": "4"}}),
    ("listener_binding", {"base_url": "http://other", "launch_host": "127.0.0.1", "launch_port": "8187"}),
])
def test_declared_residency_never_waives_other_stack_fields(monkeypatch, control, bindings, field, value):
    candidate = bindings["candidate"]
    candidate["paired_stack"]["manifest"][field] = value
    _rehash(candidate)
    monkeypatch.setattr(bc.vqm, "_post_json", lambda *_args: pytest.fail("unpaired stack reached server"))
    with pytest.raises(ValueError):
        bc.measure_candidate("http://server", "candidate", control, candidate)


@pytest.mark.parametrize("extensions", [["sampling.so"], ["sampling.so", "trtllm_utils.so", "extra.so"]])
def test_exact_role_residency_refuses_missing_and_extra_extensions(control, bindings, extensions):
    candidate = bindings["candidate"]
    candidate["paired_stack"]["manifest"]["resident_extensions"] = extensions
    _rehash(candidate)
    with pytest.raises(ValueError, match="resident_extensions"):
        bc.measure_candidate("http://server", "candidate", control, candidate)


def test_raw_fingerprint_is_recomputed_not_taken_from_binding(control, bindings):
    candidate = bindings["candidate"]
    candidate["serve_fingerprint"] = control["binding"]["serve_fingerprint"]
    with pytest.raises(ValueError, match="raw.*fingerprint"):
        bc.measure_candidate("http://server", "candidate", control, candidate)


@pytest.mark.parametrize("mutation", ["role", "artifact", "declaration", "missing", "unreadable", "campaign"])
def test_stack_proof_cannot_be_swapped_or_dropped(control, bindings, mutation):
    candidate = bindings["candidate"]
    proof = candidate["paired_stack"]
    if mutation == "role":
        proof["role"] = "bf16_control"
    elif mutation == "artifact":
        proof["contract"]["roles"]["candidate"]["artifact_id"] = "a" * 64
    elif mutation == "declaration":
        proof["contract"]["roles"]["bf16_control"]["resident_extensions"] = []
    elif mutation == "missing":
        del candidate["paired_stack"]
    elif mutation == "campaign":
        candidate["campaign_id"] = "another-campaign"
    else:
        proof["manifest"]["residency_readable"] = False
        _rehash(candidate)
    with pytest.raises(ValueError):
        bc.measure_candidate("http://server", "candidate", control, candidate)


def test_declared_receipt_cannot_be_downgraded_to_legacy_schema(control):
    control["schema"] = "prismaquant.boundary_control/1"
    with pytest.raises(ValueError, match="schema"):
        bc.replay_control(control)


def test_declared_control_cannot_erase_proof_under_new_schema(control):
    del control["binding"]["paired_stack"]
    with pytest.raises(ValueError, match="schema"):
        bc.replay_control(control)


def test_projected_stack_comparison_preserves_json_types(control, bindings):
    candidate = bindings["candidate"]
    candidate["paired_stack"]["manifest"]["gpu_count"] = True
    _rehash(candidate)
    with pytest.raises(ValueError, match="gpu_count"):
        bc.measure_candidate("http://server", "candidate", control, candidate)


ROLES = ("bf16_control", "candidate")
CONTENT_REFUSAL = "artifact_content requires model_sha and exact weight content manifest"
ARTIFACT_REFUSAL = "paired stack contract requires exact artifact_id"


class _Text(str):
    """An ordinary str subclass with no overridden behavior."""


ACCEPTED_SHA = [pytest.param("a" * 64, id="lowercase"),
                pytest.param("0123456789abcdef" * 4, id="all-hex-digits"),
                pytest.param(_Text("b" * 64), id="str-subclass")]
REFUSED_SHA = [pytest.param("A" * 64, id="uppercase"),
               pytest.param("a" * 63 + "A", id="one-uppercase"),
               pytest.param("a" * 63, id="short"),
               pytest.param("a" * 65, id="long"),
               pytest.param("", id="empty"),
               pytest.param("a" * 64 + "\n", id="newline-suffix"),
               pytest.param("\n" + "a" * 64, id="newline-prefix"),
               pytest.param("g" * 64, id="non-hex"),
               pytest.param(" " + "a" * 63, id="space"),
               pytest.param(_Text("A" * 64), id="str-subclass-uppercase"),
               pytest.param(b"a" * 64, id="bytes"),
               pytest.param(None, id="none"),
               pytest.param(0, id="zero"),
               pytest.param(int("1" * 64), id="integer")]


def _content(model_sha):
    return {**_artifact_content("quant"), "model_sha": model_sha}


def _stack_contract():
    return json.loads(_declared_pair_json())["candidate"]["paired_stack"]["contract"]


def _refusal(call, *args):
    with pytest.raises(Exception) as caught:
        call(*args)
    return type(caught.value), str(caught.value)


def test_boundary_declarations_use_shared_sha256_grammar(monkeypatch):
    consumer = sys.modules["prismaquant.boundary_control"]
    owner = sys.modules["prismaquant.digests"]
    real = owner.is_sha256hex
    content = _artifact_content("quant")
    contract = _stack_contract()
    expected_id = consumer.digest(content)
    seen = []

    def recording(value):
        seen.append(value)
        return real(value)

    monkeypatch.setattr(owner, "is_sha256hex", recording, raising=False)
    monkeypatch.setattr(consumer, "is_sha256hex", recording, raising=False)
    assert consumer.artifact_content_id(content) == expected_id
    assert consumer.validate_stack_contract(contract) is contract
    expected = [content["model_sha"]] + [contract["roles"][role]["artifact_id"]
                                         for role in ("bf16_control", "candidate")]
    assert seen == expected, "wrapper did not record the owner calls"


@pytest.mark.parametrize("model_sha", ACCEPTED_SHA)
def test_artifact_content_id_accepts_lowercase_sha256_text(model_sha):
    content = _content(model_sha)
    plain = _content(str(model_sha))
    assert bc.artifact_content_id(content) == bc.digest(plain)
    assert content["model_sha"] is model_sha


@pytest.mark.parametrize("model_sha", REFUSED_SHA)
def test_artifact_content_id_refuses_other_model_sha(model_sha):
    assert _refusal(bc.artifact_content_id, _content(model_sha)) == (ValueError, CONTENT_REFUSAL)


def test_artifact_content_id_checks_model_sha_before_manifest():
    content = _content("A" * 64)
    content["weight_content_manifest"] = {}
    assert _refusal(bc.artifact_content_id, content) == (ValueError, CONTENT_REFUSAL)
    content["model_sha"] = "a" * 64
    assert _refusal(bc.artifact_content_id, content) == (
        ValueError, "invalid closed weight content manifest in boundary artifact_content")


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("artifact_id", ACCEPTED_SHA)
def test_stack_contract_accepts_lowercase_artifact_id_per_role(role, artifact_id):
    contract = _stack_contract()
    contract["roles"][role]["artifact_id"] = artifact_id
    assert bc.validate_stack_contract(contract) is contract
    assert contract["roles"][role]["artifact_id"] is artifact_id


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("artifact_id", REFUSED_SHA)
def test_stack_contract_refuses_other_artifact_id_per_role(role, artifact_id):
    contract = _stack_contract()
    contract["roles"][role]["artifact_id"] = artifact_id
    assert _refusal(bc.validate_stack_contract, contract) == (ValueError, ARTIFACT_REFUSAL)


def test_stack_contract_keeps_field_precedence_for_artifact_id():
    contract = _stack_contract()
    for role in ROLES:
        contract["roles"][role]["artifact_id"] = "A" * 64
    contract["image"] = "fixture@sha256:" + "D" * 64
    assert _refusal(bc.validate_stack_contract, contract) == (
        ValueError, "invalid paired stack contract")
    contract = _stack_contract()
    contract["roles"]["candidate"]["artifact_id"] = None
    contract["roles"]["candidate"]["resident_extensions"] = ["bad name"]
    assert _refusal(bc.validate_stack_contract, contract) == (ValueError, ARTIFACT_REFUSAL)
    contract = _stack_contract()
    contract["roles"]["bf16_control"]["resident_extensions"] = ["bad name"]
    contract["roles"]["candidate"]["artifact_id"] = b"a" * 64
    assert _refusal(bc.validate_stack_contract, contract) == (
        ValueError, "paired resident_extensions must be exact sorted unique basenames")
    contract = _stack_contract()
    contract["roles"]["bf16_control"]["artifact_id"] = "a" * 64
    contract["roles"]["candidate"]["artifact_id"] = _Text("a" * 64)
    assert _refusal(bc.validate_stack_contract, contract) == (
        ValueError, "paired stack contract requires distinct treatment artifacts")


def test_stack_binding_copies_nested_contract_and_manifest(bindings):
    binding = bindings["candidate"]
    declared = binding.pop("paired_stack")
    proof = bc.bind_stack_contract(binding, declared["contract"], declared["manifest"], "candidate")
    assert proof == declared
    declared["contract"]["roles"]["candidate"]["resident_extensions"].append("changed.so")
    declared["manifest"]["package_versions"]["vllm"] = "changed"
    assert proof["contract"]["roles"]["candidate"]["resident_extensions"] == ["sampling.so", "trtllm_utils.so"]
    assert proof["manifest"]["package_versions"] == {"vllm": "pinned"}


def test_shipcard_replays_the_written_extension_status():
    from prismaquant import shipcard_slots as ss

    manifest = sf.self_manifest(image=IMAGE)
    assert manifest["native_extension_status"] == []
    assert ss._replay_native_extension_status(manifest) is None
    assert ss._serve_manifest_fingerprint(manifest) == manifest["serve_fingerprint"]


def test_shipcard_slots_serve_manifest_fingerprint_parity_with_serve_fingerprint(bindings):
    """Finding 4: pure-Python shipcard_slots helpers match tools.serve_fingerprint bit-for-bit."""
    from prismaquant import shipcard_slots as ss

    manifest = {
        **bindings["candidate"]["paired_stack"]["manifest"],
        "schema": "prismaquant.serve_manifest/1",
        "collected_at": "2026-12-04T00:00:00Z",
        "extra": {"producer_identity": {"measurement_tool": "measure_served_gold"}},
    }
    manifest["performance_stack_fingerprint"] = sf.performance_stack_fingerprint(manifest)
    manifest["serve_fingerprint"] = sf.fingerprint(manifest)
    assert ss._performance_stack_fingerprint(manifest) == sf.performance_stack_fingerprint(manifest)
    assert ss._serve_manifest_fingerprint(manifest) == sf.fingerprint(manifest)


@pytest.mark.parametrize("damage,refusal", [
    (None, None),
    ("corrupt", "census evidence digest differs"),
    ("unlisted", "files differ from finalized inventory"),
    ("symlink", "contains symlink"),
])
def test_finalized_inventory_with_two_census_files(tmp_path, damage, refusal):
    root = tmp_path / "artifact"
    root.mkdir()
    card = root / "shipcard.json"
    config = root / "quant_config.json"
    sizes = {card.name: SHIPCARD_RESERVED_BYTES, config.name: 0}
    for _ in range(8):
        inventory = {"schema": "prismaquant.cb_export_artifact_inventory.v1",
                     "scope": "all_regular_files_recursive", "file_bytes": sizes,
                     "export_directory_bytes": sum(sizes.values())}
        config.write_text(json.dumps({"provenance": {"artifact_inventory": inventory}}))
        if config.stat().st_size == sizes[config.name]:
            break
        sizes[config.name] = config.stat().st_size
    open_shipcard(root)
    before = sf.artifact_binding(root)
    evidence = []
    for raw in (b'{"checkpoint":"/first"}', b'{"checkpoint":"/second"}'):
        digest = hashlib.sha256(raw).hexdigest()
        path = root / f"shipcard.route-census-{digest}.json"
        path.write_bytes(raw)
        evidence.append(path)
    retained, current = evidence
    assert retained.is_file() and current.is_file()
    if damage == "corrupt":
        retained.write_bytes(retained.read_bytes().replace(b"first", b"other"))
    elif damage == "unlisted":
        (root / "unlisted.json").write_bytes(retained.read_bytes())
    elif damage == "symlink":
        target = tmp_path / retained.name
        retained.rename(target)
        retained.symlink_to(target)
    if refusal is None:
        assert sf.artifact_binding(root) == before
    else:
        with pytest.raises(ValueError, match=refusal):
            sf.artifact_binding(root)
