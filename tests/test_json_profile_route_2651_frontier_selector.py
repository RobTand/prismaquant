import hashlib
import json

from prismaquant import digests, layer_config, select_validated_frontier as selector
from prismaquant.footprint import assignment_serialization_sha256
from prismaquant.layer_config import RESOLVED_ASSIGNMENT_SCHEMA


def test_resolved_assignment_payload_uses_direct_utf8_strict(tmp_path, monkeypatch):
    source = str(tmp_path / "café.json")
    assignment = {"model.layers.0.self_attn.q_proj": "NVFP4"}
    identity = assignment_serialization_sha256(assignment)
    payload = {
        "schema": RESOLVED_ASSIGNMENT_SCHEMA,
        "source_path": source,
        "assignment": assignment,
        "assignment_sha256": identity,
    }
    from prismaquant.digests import DIRECT_UTF8_STRICT
    scope = "last_token"
    evidence = dict(kl_scope=scope, draw_digest="a"*32, cache_sha256="c"*64, render_files=[],
                    source_binding={"checkpoint": "synthetic"})
    payload["measurement_inputs"] = evidence
    expected = json.dumps(
        payload, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")
    validation = tmp_path / "validation.json"
    receipt = {"calibration": dict(kl_scope=scope, calib_hash=evidence["draw_digest"]), "results": [{
        "kl_scope": scope,
        "label": "candidate",
        "path": source,
        "bpp": 2.3, "bpp_scope": "body_assignment_tensor_payload",
        "last_token_kl": 0.01,
        "assignment_sha256": identity,
        "resolved_assignment_payload": payload,
        "resolved_assignment_payload_sha256": hashlib.sha256(expected).hexdigest(),
    }]}
    validation.write_text(json.dumps(receipt))

    owner_outputs = []
    hash_inputs = []
    real_text = digests.JsonProfile.text
    real_hash = layer_config.text_sha256hex

    def record_text(self, value):
        text = real_text(self, value)
        if self is digests.DIRECT_UTF8_STRICT and value == payload:
            owner_outputs.append(text)
        return text

    def record_hash(text):
        hash_inputs.append(text)
        return real_hash(text)

    monkeypatch.setattr(digests.JsonProfile, "text", record_text)
    monkeypatch.setattr(layer_config, "text_sha256hex", record_hash)
    selector.main([
        "--validation-json", str(validation),
        "--mode", "best-kl",
        "--output-layer-config", str(tmp_path / "layer_config.json"),
        "--output-assignment", str(tmp_path / "assignment.json"),
        "--output-summary", str(tmp_path / "summary.json"),
    ])

    assert [text.encode("utf-8") for text in hash_inputs] == [expected]
    assert any(text is hash_inputs[0] for text in owner_outputs), (
        "The selector must hash the text from DIRECT_UTF8_STRICT."
    )
