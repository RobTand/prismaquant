import hashlib
import json
import os
import subprocess
import sys

import pytest


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _facts(raw):
    return {"sha256": _sha(raw), "bytes": len(raw)}


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


@pytest.fixture
def evidence(tmp_path):
    served = tmp_path / "model"
    tokenizer_dir = tmp_path / "tokenizer"
    served.mkdir()
    tokenizer_dir.mkdir()
    tensors = {"weight": {"dtype": "U8", "shape": [3], "data_offsets": [0, 3]}}
    header = _encode(tensors)
    weight = b"abc"
    shard = len(header).to_bytes(8, "little") + header + weight
    filename = "model.safetensors"
    (served / filename).write_bytes(shard)
    vocab = {"hi": 0}
    backend = {"model": {"vocab": vocab}}
    tokenizer_bytes = _encode(backend)
    (tokenizer_dir / "tokenizer.json").write_bytes(tokenizer_bytes)
    tokenizer_files = {"tokenizer.json": _facts(tokenizer_bytes)}
    specials = dict.fromkeys(("bos", "eos", "pad", "unk", "sep", "cls", "mask"))
    expected = {
        "endpoint": "http://127.0.0.1:8158", "served_alias": "tiny-local",
        "attempt_id": "listener/boot/11/100", "ranks": [0, 1],
        "artifacts": {filename: _facts(shard)},
        "tokenizer": {"files": tokenizer_files, "backend": backend, "vocab": vocab,
                      "special_ids": specials},
    }
    owner = {"host": "listener", "boot_id": "boot", "pid": 11, "start_ticks": 100, "started_unix": 1}
    request_id = "runtime-observation"
    source = {**_facts(shard), "data_start": 8 + len(header), "tensors": tensors}
    ranks = []
    for rank, start, end in ((0, 0, 2), (1, 2, 3)):
        observed = _facts(weight[start:end])
        ranks.append({
            "rank": rank, "world_size": 2, "owner": dict(owner, pid=21 + rank),
            "request_id": request_id, "observed_unix": 5,
            "models": [{
                "model_path": str(served), "load_started_unix": 2, "load_finished_unix": 3,
                "files": {filename: source},
                "inputs": [{"file": filename, "tensor": "weight", "start": start, "end": end,
                            "sha256": observed["sha256"], "source_sha256": observed["sha256"],
                            "target": "weight", "loaded_unix": 3}],
                "resident": {"weight": {**observed, "dtype": "U8", "shape": [end - start]}},
            }],
        })
    witness = {
        "schema": "prismaquant.endpoint_runtime_witness.v1",
        "listener": {"endpoint": expected["endpoint"], "served_alias": expected["served_alias"],
                     "owner": owner},
        "launch": {"attempt_id": expected["attempt_id"], "ranks": expected["ranks"][:]},
        "lifetime": {"request_id": request_id, "started_unix": 4, "finished_unix": 6},
        "artifacts": ranks,
        "tokenizer": {"path": str(tokenizer_dir), "request_id": request_id, "observed_unix": 5,
                      "files": {"tokenizer.json": {**tokenizer_files["tokenizer.json"], "content": backend}},
                      "backend": backend, "vocab": vocab, "special_ids": specials},
        "byte_coverage": {"kind": "successful-loader-inputs-and-post-load-resident-state",
                          "files": [filename], "tensor_payload_bytes": 3},
        "qualification_scope": "runtime_byte_binding",
    }
    return served, tokenizer_dir, expected, witness


def _publication(path, witness):
    raw = _encode(dict(witness, fingerprint=_sha(_encode(witness)))) + b"\n"
    path.write_bytes(raw)
    return {"path": str(path), "sha256": _sha(raw)}


@pytest.mark.parametrize("input_name", ["witness.json", "expected.json"])
@pytest.mark.parametrize("kind", ["symlink", "directory", "fifo"])
def test_public_verifier_refuses_nonregular_json(tmp_path, evidence, input_name, kind):
    served, tokenizer, expected, witness = evidence
    publication = _publication(tmp_path / "witness.json", witness)
    expected_path = tmp_path / "expected.json"
    expected_path.write_bytes(_encode(expected))
    path = tmp_path / input_name
    target = path.rename(path.with_suffix(".original"))
    if kind == "symlink":
        path.symlink_to(target)
    elif kind == "directory":
        path.mkdir()
    else:
        os.mkfifo(path)

    result = subprocess.run(
        [sys.executable, "-m", "prismaquant.served_task_witness", publication["path"],
         "--witness-sha256", publication["sha256"], "--expected", str(expected_path),
         "--served-dir", str(served), "--tokenizer-dir", str(tokenizer)],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 4, result.stderr or result.stdout
    assert json.loads(result.stdout)["verdict"] == "refused"


def test_public_verifier_reports_recorded_scope(tmp_path, evidence, capsys):
    from prismaquant.served_task_witness import main

    served, tokenizer, expected, witness = evidence
    publication = _publication(tmp_path / "witness.json", witness)
    expected_path = tmp_path / "expected.json"
    expected_path.write_bytes(_encode(expected))
    argv = [publication["path"], "--witness-sha256", publication["sha256"],
            "--expected", str(expected_path), "--served-dir", str(served),
            "--tokenizer-dir", str(tokenizer)]
    assert main(argv) == 0
    assert json.loads(capsys.readouterr().out) == {
        "schema": "prismaquant.endpoint_witness_verdict.v1", "mode": "offline", "verdict": "valid",
        "proof_scope": "recorded_runtime_byte_binding", "current_endpoint_verified": False, "reason": None,
    }
    (tokenizer / "tokenizer.json").unlink()
    assert main(argv) == 4
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["verdict"] == "refused"
    assert verdict["proof_scope"] is None
    assert verdict["current_endpoint_verified"] is False


@pytest.mark.parametrize(("change", "reason"), [
    ("alias_only", "receipt fields differ"),
    ("size_only", "loaded source fields differ"),
    ("missing_rank", "artifact ranks are incomplete"),
    ("rank_mismatch", "receipt ranks differ from expected ranks"),
    ("tokenizer_mismatch", "expected tokenizer vocab differs"),
    ("boolean_token_id", "tokenizer vocab.*integer token ID"),
    ("boolean_expected_special_id", "expected tokenizer special_ids.*integer token ID"),
    ("float_coverage_bytes", "tensor_payload_bytes.*integer"),
    ("attempt_mismatch", "expected attempt differs"),
    ("loader_digest_tamper", "artifact tensor bytes differ from loaded input"),
    ("artifact_tamper", "artifact file bytes differ from loaded source"),
    ("tokenizer_tamper", "tokenizer file bytes differ from server observations"),
    ("forged_receipt", "owned bytes.*identity mismatch"),
])
def test_public_verifier_refuses_bad_evidence(tmp_path, evidence, change, reason):
    from prismaquant.served_task_witness import verify_served_task_witness

    served, tokenizer, expected, witness = evidence
    if change == "alias_only":
        witness = {"served_alias": expected["served_alias"]}
    elif change == "size_only":
        del witness["artifacts"][0]["models"][0]["files"]["model.safetensors"]["sha256"]
    elif change == "missing_rank":
        witness["artifacts"].pop()
    elif change == "rank_mismatch":
        expected["ranks"] = [0]
    elif change == "tokenizer_mismatch":
        expected["tokenizer"]["vocab"] = {"hi": 1}
    elif change == "boolean_token_id":
        witness["tokenizer"]["vocab"] = expected["tokenizer"]["vocab"] = {"hi": False}
    elif change == "boolean_expected_special_id":
        expected["tokenizer"]["special_ids"] = {**expected["tokenizer"]["special_ids"], "eos": False}
    elif change == "float_coverage_bytes":
        witness["byte_coverage"]["tensor_payload_bytes"] = 3.0
    elif change == "attempt_mismatch":
        expected["attempt_id"] = "listener/boot/99/100"
    elif change == "loader_digest_tamper":
        item = witness["artifacts"][0]["models"][0]["inputs"][0]
        item["sha256"] = item["source_sha256"] = _sha(b"de")
    elif change == "artifact_tamper":
        shard = served / "model.safetensors"
        shard.write_bytes(shard.read_bytes()[:-3] + b"def")
    elif change == "tokenizer_tamper":
        (tokenizer / "tokenizer.json").write_bytes(_encode({"model": {"vocab": {"hi": 1}}}))
    path = tmp_path / "witness.json"
    publication = _publication(path, witness)
    if change == "forged_receipt":
        witness["artifacts"][0]["owner"]["pid"] = 99
        _publication(path, witness)

    with pytest.raises(ValueError, match=reason):
        verify_served_task_witness(publication, expected=expected, served_dir=served, tokenizer_dir=tokenizer)


@pytest.mark.parametrize(("change", "reason"), [
    ("launch_argv_only", "receipt fields differ"),
    ("input_manifest_only", "receipt fields differ"),
    ("endpoint_mismatch", "expected endpoint differs"),
])
def test_public_verifier_refuses_launch_argv_manifest_and_endpoint_mismatch(tmp_path, evidence, change, reason):
    from prismaquant.served_task_witness import verify_served_task_witness

    served, tokenizer, expected, witness = evidence
    if change == "launch_argv_only":
        witness = {"launch_argv": ["vllm", "serve", str(served)], "served_alias": expected["served_alias"]}
    elif change == "input_manifest_only":
        witness = {"input_manifest": {"artifacts": expected["artifacts"]}}
    elif change == "endpoint_mismatch":
        expected["endpoint"] = "http://127.0.0.1:9999"
    publication = _publication(tmp_path / "witness.json", witness)
    with pytest.raises(ValueError, match=reason):
        verify_served_task_witness(publication, expected=expected, served_dir=served, tokenizer_dir=tokenizer)


def test_inspect_and_expected_loader_report_offline_scope_and_enforce_bytes(tmp_path, evidence):
    from prismaquant.served_task_witness import inspect_served_task_witness, load_served_task_witness_expected

    served, tokenizer, expected, witness = evidence
    publication = _publication(tmp_path / "witness.json", witness)
    expected_path = tmp_path / "expected.json"
    expected_raw = _encode(expected)
    expected_path.write_bytes(expected_raw)
    expected_binding = {"path": str(expected_path), "sha256": _sha(expected_raw)}

    loaded = load_served_task_witness_expected(expected_binding)
    summary = inspect_served_task_witness(
        publication, expected=loaded, served_dir=served, tokenizer_dir=tokenizer, prove_files=True,
    )
    assert summary["proof_scope"] == "recorded_runtime_byte_binding"
    assert summary["verification_mode"] == "offline"
    assert summary["current_endpoint_verified"] is False
    assert summary["endpoint"] == expected["endpoint"]
    assert summary["served_alias"] == expected["served_alias"]
    assert summary["attempt_id"] == expected["attempt_id"]
    assert summary["ranks"] == expected["ranks"]
    assert summary["artifact_files"] == expected["artifacts"]
    assert summary["tokenizer_files"] == expected["tokenizer"]["files"]

    # Tampering expected bytes must refuse via the bound digest.
    expected_path.write_bytes(_encode({**expected, "served_alias": "other"}))
    with pytest.raises(ValueError, match="expected facts owned bytes identity mismatch"):
        load_served_task_witness_expected(expected_binding)

    # prove_files=False still verifies witness join and expectations without disk file rehash.
    (served / "model.safetensors").unlink()
    offline_summary = inspect_served_task_witness(
        publication, expected=loaded, served_dir=None, tokenizer_dir=None, prove_files=False,
    )
    assert offline_summary == summary
    with pytest.raises(ValueError, match="expected attempt differs"):
        inspect_served_task_witness(
            publication, expected={**loaded, "attempt_id": "listener/boot/99/100"},
            served_dir=None, tokenizer_dir=None, prove_files=False,
        )
