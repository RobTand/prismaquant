"""Actual PPL CLI population intake with declared external-service doubles."""
from __future__ import annotations

import copy
import io
import json
import math
from types import SimpleNamespace
import urllib.request

import pytest

from tools import measure_served_gold as gold


@pytest.fixture(scope="module")
def ppl_inputs(tmp_path_factory):
    artifact = tmp_path_factory.mktemp("ppl_inputs")
    (artifact / "config.json").write_text('{"vocab_size":2}')
    (artifact / "tokenizer.json").write_text('{"audit_tokenizer_double":true}')
    ckpt_id = gold.checkpoint_identity(artifact)
    models_identity = {
        "response_object": "list",
        "model_count": 1,
        "model": {
            "id": "tiny", "object": "model", "owned_by": "vllm",
            "root": str(artifact), "max_model_len": 4096,
        },
    }
    listener = {
        "schema": "prismaquant.server_listener_binding/1",
        "base_url": "http://audit.invalid",
        "launch_host": "0.0.0.0",
        "launch_port": 80,
        "listeners": [{"address": "0.0.0.0", "port": 80}],
    }
    host_id = {"hostname": "audit-host", "boot_id": "audit-boot-id"}
    manifest = dict(
        schema=gold.SERVE_MANIFEST_SCHEMA,
        served_model_name="tiny",
        speculative_config=None,
        quantization="compressed-tensors",
        host_identity=host_id,
        gpu_uuid=None,
        processes=[],
        listener_binding=listener,
        checkpoint_identity=ckpt_id,
        models_endpoint_binding={
            "schema": "prismaquant.server_models_endpoint_binding/1",
            "canonical_identity_sha256": gold._canonical_sha256(models_identity),
            **models_identity,
        },
        serve_session_id=gold._canonical_sha256({
            "host_identity": host_id,
            "gpu_uuid": None,
            "process_identity_sha256": [],
            "listener": listener,
        }),
        performance_stack_fingerprint="7f2fd008ce6b77071cbeebec61a27f284af0b3628a9977648ac73b237ca7507b",
        serve_fingerprint="81037d5b721c35587040c090a0906b2688dfa579ccea89553933470d7be4d585",
    )
    (artifact / "serve_manifest.json").write_text(json.dumps(manifest))
    corpus = tmp_path_factory.mktemp("ppl_corpus") / "corpus.txt"
    corpus.write_text("zero one zero one zero one zero one")
    return artifact, corpus


@pytest.fixture
def endpoint(ppl_inputs, tmp_path, monkeypatch):
    artifact, corpus = ppl_inputs
    state = SimpleNamespace(defect=None, requests=[], output=tmp_path / "ppl.json")
    # The live-session check (PID namespace + socket inode) is covered by
    # test_measure_served_gold.py; this audit is about scored positions.
    monkeypatch.setattr(gold, "verify_live_listener_session", lambda manifest, *, base_url: None)
    model_row = {
        "id": "tiny", "object": "model", "created": 1700000001,
        "root": str(artifact), "owned_by": "vllm", "max_model_len": 4096,
    }

    def get(url, **kwargs):
        assert url == "http://audit.invalid/v1/models"
        return SimpleNamespace(json=lambda: {"data": [dict(model_row)]})

    def urlopen(url, **kwargs):
        assert url == "http://audit.invalid/metrics"
        return io.BytesIO(b"# ordinary endpoint; no speculative decoding counters\n")

    def post(url, *, json, **kwargs):
        assert url == "http://audit.invalid/v1/completions"
        assert json["model"] == "tiny" and json["prompt_logprobs"] == 0
        assert json["prompt"] == [0, 1, 0, 1]
        state.requests.append(copy.deepcopy(json))
        rows = [None, *({str(token): {"logprob": math.log(0.75)}}
                        for token in json["prompt"][1:])]
        if state.defect == "empty_row":
            rows[2] = {}
        elif state.defect == "actual_token_missing":
            rows[2] = {"1": {"logprob": math.log(0.25)}}  # actual token is 0
        elif state.defect == "short_response":
            rows.pop()
        return SimpleNamespace(json=lambda: {"choices": [{"prompt_logprobs": rows}]})

    # Only external service, tokenizer and source-identity recorder are doubles.
    monkeypatch.setattr(gold.requests, "get", get)
    monkeypatch.setattr(gold.requests, "post", post)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(gold, "_tokenize", lambda *args: [0, 1] * 4)
    monkeypatch.setattr(gold, "_producer_identity", lambda: {
        "git_commit": "e" * 40, "measurement_tool": gold.MEASUREMENT_TOOL})
    state.argv = ["ppl", "--base-url", "http://audit.invalid", "--model", "tiny",
                  "--artifact-dir", str(artifact), "--corpus", str(corpus),
                  "--seqlen", "4", "--max-tokens", "8", "--out", str(state.output)]
    return state


@pytest.mark.parametrize("defect", ["empty_row", "actual_token_missing", "short_response"])
def test_ppl_refuses_incomplete_noninitial_position_evidence(endpoint, defect):
    endpoint.defect = defect
    refusal = None
    try:
        gold.main(endpoint.argv)
    except (SystemExit, ValueError, RuntimeError) as exc:
        refusal = str(exc)
    assert endpoint.requests, "fixture never reached actual completion intake"
    published = endpoint.output.read_text() if endpoint.output.exists() else None
    assert refusal is not None, f"accepted {defect} as full-window PPL: {published}"
    assert any(word in refusal.lower() for word in (
        "position", "logprob", "window", "coverage", "count", "incomplete",
        "token", "population", "length")), refusal
    assert not endpoint.output.exists(), published


def test_ppl_accepts_first_null_and_scores_every_other_actual_token(endpoint):
    assert gold.main(endpoint.argv) == 0
    record = json.loads(endpoint.output.read_bytes())
    assert len(endpoint.requests) == record["n_samples"] == 2
    assert record["n_tokens_scored"] == 6
    assert record["mean_nll"] == pytest.approx(-math.log(0.75))
    assert record["ppl"] == pytest.approx(1 / 0.75)
    assert record["calibration_contract"]["n_windows"] == 2
    assert record["calibration_contract_sha256"] == gold._canonical_sha256(
        record["calibration_contract"])


def test_ppl_excludes_a_trailing_singleton_from_both_window_counts(endpoint, monkeypatch):
    monkeypatch.setattr(gold, "_tokenize", lambda *args: [0, 1] * 4 + [0])
    endpoint.argv[endpoint.argv.index("--max-tokens") + 1] = "9"
    assert gold.main(endpoint.argv) == 0
    record = json.loads(endpoint.output.read_bytes())
    assert len(endpoint.requests) == record["n_samples"] == 2
    assert record["calibration_contract"]["n_tokens_selected"] == 9
    assert record["calibration_contract"]["n_windows"] == 2
    assert record["n_tokens_scored"] == 6
    assert record["ppl"] == pytest.approx(1 / 0.75)
    gold.recorded_calibration_contract(record)
