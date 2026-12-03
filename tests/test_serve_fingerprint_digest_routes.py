"""Check the exact bytes hashed by the standalone serve fingerprint tool."""

import base64
import hashlib
import json
from pathlib import Path

import pytest

from tools import serve_fingerprint as tool


def test_five_fingerprint_sites_use_the_public_digest_owner(tmp_path, monkeypatch):
    owner_loader = getattr(tool, "_digest_owner", None)
    assert callable(owner_loader)
    owner = owner_loader()
    real = owner["bytes_sha256hex"]
    seen = []

    def record(raw):
        seen.append(raw)
        return real(raw)

    monkeypatch.setitem(owner, "bytes_sha256hex", record)

    def original(value, **options):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), **options).encode("utf-8")

    payload = {"z": "café\0雪", "a": 3}
    canonical = original(payload, allow_nan=False)
    assert tool._canonical_sha256(payload) == hashlib.sha256(canonical).hexdigest()
    with pytest.raises(ValueError, match="Out of range float values"):
        tool._canonical_sha256({"bad": float("nan")})
    assert tool.fingerprint(payload) == hashlib.sha256(original(payload)).hexdigest()

    with monkeypatch.context() as host:
        host.setattr(Path, "read_text", lambda *_: " AABB\n")
        host.setattr(tool, "_readlink", lambda _: "pid:[42]")
        assert tool.host_identity()["machine_id_sha256"] == hashlib.sha256(b"aabb").hexdigest()

    inventory = {
        "schema": "prismaquant.cb_export_artifact_inventory.v1",
        "scope": "all_regular_files_recursive",
        "file_bytes": {"quant_config.json": 512},
        "export_directory_bytes": 512,
    }
    quant = json.dumps({"provenance": {"artifact_inventory": inventory}}).encode()
    path = tmp_path / "quant_config.json"
    path.write_bytes(quant.ljust(512))
    binding = tool.artifact_binding(tmp_path)
    inventory_raw = original(inventory, allow_nan=False)
    assert binding["artifact_inventory_sha256"] == hashlib.sha256(inventory_raw).hexdigest()

    raw = json.dumps({"object": "list", "data": [
        {"object": "model", "id": "test", "created": 1, "root": "/r", "owned_by": "café\0"}
    ]}).encode("utf-8")
    response = tool.models_endpoint_binding_from_bytes(
        raw, request_url="http://x/v1", expected_served_model="test")
    assert response["response_sha256"] == hashlib.sha256(raw).hexdigest()
    identity = {key: response[key] for key in ("response_object", "model_count", "model")}
    assert seen == [canonical, original(payload), b"aabb", inventory_raw, raw,
                    original(identity, allow_nan=False)]

    file_digest = hashlib.sha256(path.read_bytes())
    assert tool._file_identity(path) == {"bytes": 512, "sha256": file_digest.hexdigest()}
    with pytest.raises(FileNotFoundError):
        tool._file_identity(tmp_path / "missing")
    encoded = base64.urlsafe_b64encode(file_digest.digest()).rstrip(b"=").decode("ascii")
    assert tool._decode_record_sha256("sha256=" + encoded, path="entry",
                                      distribution_name="vllm") == file_digest.hexdigest()
    with pytest.raises(ValueError, match="invalid sha256 for entry"):
        tool._decode_record_sha256("sha256=YQ", path="entry", distribution_name="vllm")
    assert len(seen) == 6
