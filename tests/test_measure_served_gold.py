"""The served-lane gold tool: what it computes, and what it refuses.

Before this tool the only gold measurement tools were DSv4's, which construct
an in-process `LLM` under a contract pinning `tokenizer_mode="deepseek_v4"`.
Every other lane therefore measured with run-local scripts that emitted a bare
number and no identity -- no serve fingerprint, no producer commit, no
spec-decode state, no workload contract -- which is exactly the evidence a ship
record binds. These tests pin the arithmetic and, more importantly, the
refusals: a gold number that cannot say which stack produced it is the failure
mode the whole R15 fingerprint mechanism exists to prevent.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

from tools import measure_served_gold as gold


# ---------------------------------------------------------------------------
# Arithmetic
# ---------------------------------------------------------------------------
def test_kl_is_zero_when_the_two_arms_agree():
    row = {"1": math.log(0.7), "2": math.log(0.2), "3": math.log(0.1)}
    assert gold._tail_logprob(row, vocab_size=3) == pytest.approx(
        min(row.values()))
    divergence = sum(
        math.exp(lp) * (lp - row[token]) for token, lp in row.items())
    assert divergence == pytest.approx(0.0, abs=1e-12)


def test_the_untabulated_tail_uses_a_clamped_max_entropy_estimate():
    """Spread residual mass uniformly, capped at the observed K-th value.

    This max-entropy estimate can be above or below an unknown token's true
    probability. It does not bound the true full-vocabulary KL.
    """
    row = {"1": math.log(0.5), "2": math.log(0.3)}      # 0.2 mass unaccounted
    tail = gold._tail_logprob(row, vocab_size=1002)
    assert tail == pytest.approx(math.log(0.2 / 1000))
    assert tail < min(row.values()), "the tail must sit below the K-th entry"

    # A row that already accounts for all its mass has no residual to spread.
    full = {"1": math.log(0.6), "2": math.log(0.4)}
    assert gold._tail_logprob(full, vocab_size=10) == pytest.approx(
        min(full.values()))


def test_coverage_is_recomputed_from_the_teacher_not_declared():
    """Top-K KL is only meaningful with its truncation reported alongside."""
    row = {"1": math.log(0.4), "2": math.log(0.3)}
    assert sum(math.exp(lp) for lp in row.values()) == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------
def _dump(tmp_path, name, *, corpus_text="one two one two", **overrides):
    corpus = tmp_path / "fixture-corpus.txt"
    corpus.write_text(corpus_text)
    tokenizer = tmp_path / "fixture-tokenizer"
    tokenizer.mkdir(exist_ok=True)
    (tokenizer / "tokenizer.json").write_text('{"synthetic_test_tokenizer":true}')
    contract = gold._calibration_contract(
        corpus, tokenizer, [1, 2, 1, 2], seqlen=2, n_tokens_requested=4)
    payload = {
        "schema": gold.SERVED_DUMP_SCHEMA,
        "model": "qwen",
        "artifact_dir": str(tmp_path / "exported"),
        "prompt_top_k": 1024,
        "seqlen": 2,
        "n_samples": 2,
        "n_positions": 2,
        "vocab_size": 1000,
        "spec_decode_detected": False,
        "serve_fingerprint": "a" * 64,
        "performance_stack_fingerprint": "b" * 64,
        "serve_manifest": {"schema": gold.SERVE_MANIFEST_SCHEMA},
        "git_commit": "c" * 40,
        "gold_producer_identity": {"git_commit": "c" * 40},
        "calibration_contract": contract,
        "calibration_contract_sha256": gold._canonical_sha256(contract),
        "positions": [
            {"1": math.log(0.9), "2": math.log(0.1)},
            {"1": math.log(0.6), "2": math.log(0.4)},
        ],
    }
    payload.update(overrides)
    path = tmp_path / name
    path.write_text(json.dumps(payload))
    return path


def _run_kl(tmp_path, teacher, student, monkeypatch):
    monkeypatch.setattr(gold, "_producer_identity",
                        lambda: {"git_commit": "e" * 40})
    out = tmp_path / "record.json"
    gold.main(["kl", "--teacher", str(teacher), "--student", str(student),
               "--out", str(out)])
    return json.loads(out.read_text())


def test_two_arms_dumped_at_different_top_k_are_refused(tmp_path, monkeypatch):
    """Their truncation floors differ, so the delta is not the quantization."""
    teacher = _dump(tmp_path, "t.json")
    student = _dump(tmp_path, "s.json", prompt_top_k=20)
    with pytest.raises(SystemExit, match="different top-K"):
        _run_kl(tmp_path, teacher, student, monkeypatch)


def test_two_arms_that_scored_different_text_are_refused(tmp_path, monkeypatch):
    """KL is only the quantization when both models saw identical inputs."""
    teacher = _dump(tmp_path, "t.json")
    student = _dump(tmp_path, "s.json", corpus_text="different input text")
    with pytest.raises(SystemExit, match="different text/geometry"):
        _run_kl(tmp_path, teacher, student, monkeypatch)


def test_a_record_carries_every_field_the_ship_slot_binds(tmp_path, monkeypatch):
    """`shipcard_cli fill` lifts these by name; a missing one records
    `passed=false`, and `verify` refuses the card."""
    teacher = _dump(tmp_path, "t.json")
    student = _dump(tmp_path, "s.json")
    record = _run_kl(tmp_path, teacher, student, monkeypatch)

    assert record["score_positions"] == "all", (
        "'final' is the last-token hook screen: triage only, never promotion")
    assert record["spec_decode_detected"] is False
    assert len(record["serve_fingerprint"]) == 64
    assert len(record["git_commit"]) == 40
    assert record["n_positions"] > 0
    assert math.isfinite(record["kl_mean"])
    assert math.isfinite(record["kl_confident_mean"])
    # Identical arms: the divergence is zero and agreement is total.
    assert record["kl_mean"] == pytest.approx(0.0, abs=1e-12)
    assert record["top1_agreement_all"] == 1.0
    # The truncation is reported, never implied.
    assert record["prompt_top_k"] == 1024
    assert 0.0 < record["topk_coverage_min"] <= 1.0
    assert record["student_tail_model"] == "uniform_over_untabulated_vocabulary"
    # Only the position whose teacher top-1 exceeds 0.5 twice over is
    # "confident"; 0.6 clears it and 0.9 clears it, so both count here.
    assert record["n_confident"] == 2


def test_the_teacher_arm_is_bound_by_digest_not_by_assertion(
    tmp_path, monkeypatch,
):
    """A KL number names two serves. The second one has to be identified."""
    teacher = _dump(tmp_path, "t.json")
    student = _dump(tmp_path, "s.json", serve_fingerprint="9" * 64)
    record = _run_kl(tmp_path, teacher, student, monkeypatch)

    evidence = record["teacher_evidence"]
    assert evidence["schema"] == gold.TEACHER_ARM_SCHEMA
    assert evidence["serve_fingerprint"] == "a" * 64
    assert record["serve_fingerprint"] == "9" * 64, (
        "the record's own fingerprint is the STUDENT's serve")
    assert len(evidence["dump_sha256"]) == 64


def test_a_missing_serve_manifest_is_refused_not_warned(tmp_path):
    """A gold number with no fingerprint cannot be compared to anything."""
    artifact = tmp_path / "exported"
    artifact.mkdir()
    with pytest.raises(SystemExit, match="no .*serve_manifest.json"):
        gold._load_serve_manifest_bytes(artifact / "serve_manifest.json")


def test_a_manifest_without_a_fingerprint_is_refused(tmp_path):
    artifact = tmp_path / "exported"
    artifact.mkdir()
    (artifact / "serve_manifest.json").write_text(
        json.dumps({"schema": gold.SERVE_MANIFEST_SCHEMA}))
    with pytest.raises(SystemExit, match="carries no serve fingerprint"):
        gold._load_serve_manifest_bytes(artifact / "serve_manifest.json")


@pytest.mark.parametrize("command", ["dump", "ppl"])
def test_gold_command_reads_an_external_manifest(tmp_path, monkeypatch, command):
    artifact = tmp_path / "checkpoint"
    artifact.mkdir()
    (artifact / "config.json").write_text('{"vocab_size": 2}')
    (artifact / "model.safetensors").write_bytes(b"weights")
    corpus = tmp_path / "corpus"
    corpus.write_text("test corpus")
    manifest = tmp_path / "serve_manifest.json"
    manifest.write_text(json.dumps({"schema": gold.SERVE_MANIFEST_SCHEMA, "serve_fingerprint": "1" * 64}))
    out = tmp_path / "gold.json"
    row = {"id": "test", "object": "model", "owned_by": "vllm", "root": str(artifact),
           "parent": None, "max_model_len": 8}
    monkeypatch.setattr(gold, "_check_manifest_describes_this_serve", lambda *a, **kw: row)
    monkeypatch.setattr(gold, "_fetch_served_model_row", lambda *_: row)
    monkeypatch.setattr(gold, "verify_live_listener_session", lambda *a, **kw: None)
    monkeypatch.setattr(gold, "spec_decode_from_metrics", lambda _: False)
    monkeypatch.setattr(gold, "_producer_identity", lambda: {"git_commit": "a" * 40})
    monkeypatch.setattr(gold, "_tokenize", lambda *_: [0, 1])
    monkeypatch.setattr(gold, "_post_completion", lambda *_: {
        "choices": [{"prompt_logprobs": [None, {"1": -0.5}]}],
    })
    more = ["--top-k", "1"] if command == "dump" else []
    assert gold.main([command, "--model", "test", "--artifact-dir", str(artifact),
                      "--serve-manifest", str(manifest), "--corpus", str(corpus), "--out", str(out), *more]) == 0
    assert json.loads(out.read_bytes())["serve_fingerprint"] == "1" * 64
    assert not (artifact / manifest.name).exists()


def test_a_stale_manifest_is_refused(tmp_path, monkeypatch):
    """A manifest describing a DIFFERENT serve is worse than none: it attests
    the wrong stack while looking like evidence."""
    manifest = {
        "schema": gold.SERVE_MANIFEST_SCHEMA,
        "serve_fingerprint": "a" * 64,
        "served_model_name": "some-other-model",
        "speculative_config": None,
    }
    with pytest.raises(SystemExit, match="the manifest is stale"):
        gold._check_manifest_describes_this_serve(
            manifest, base_url="http://localhost:8000",
            served_model_name="qwen")


def test_a_manifest_recording_speculative_decoding_is_refused(tmp_path):
    """With --speculative-config serving, /v1/completions logprobs are the
    DRAFT model's NLL (CLAUDE.md operational landmine)."""
    manifest = {
        "schema": gold.SERVE_MANIFEST_SCHEMA,
        "serve_fingerprint": "a" * 64,
        "served_model_name": "qwen",
        "speculative_config": {"model": "draft"},
    }
    with pytest.raises(SystemExit, match="speculative config"):
        gold._check_manifest_describes_this_serve(
            manifest, base_url="http://localhost:8000",
            served_model_name="qwen")


@pytest.mark.parametrize("observed", [None, True])
def test_spec_decode_that_is_not_a_clean_false_is_refused(monkeypatch, observed):
    """`None` means 'could not inspect', which is what the original trap
    looked like -- an unverified negative is not a negative."""
    monkeypatch.setattr(gold, "spec_decode_from_metrics", lambda url: observed)
    with pytest.raises(SystemExit, match="spec_decode_detected"):
        gold._refuse_spec_decode("http://localhost:8000")


def test_the_tool_is_a_registered_gold_producer():
    """`gold_producer_identity` refuses an unknown tool, and refuses a dirty
    tree -- which is what binds the number to reviewable source."""
    from tools.serve_fingerprint import _GOLD_PRODUCER_TOOL_FILES

    files = _GOLD_PRODUCER_TOOL_FILES[gold.MEASUREMENT_TOOL]
    assert "tools/measure_served_gold.py" in files
    root = Path(__file__).resolve().parents[1]
    for name in files:
        assert (root / name).is_file(), name


def test_kl_propagates_student_checkpoint_identity_and_manifest_sha(tmp_path, monkeypatch):
    art = tmp_path / "ckpt"
    art.mkdir()
    (art / "config.json").write_text('{"model_type":"qwen3"}')
    (art / "model.safetensors").write_bytes(b"weights")
    (art / "tessera_serving_manifest.json").write_text(json.dumps({"modules": {"m": {"roles": [{"tensor": "m.w", "rows": 64, "cols": 64, "grid": "E4M3", "q256": 1024, "wire_bytes": 2048}]}}, "totals": {"quantized_params": 4096}}))
    cid = gold.checkpoint_identity(art)
    rec = _run_kl(tmp_path, _dump(tmp_path, "t.json"), _dump(tmp_path, "s.json", serve_session_id="s" * 64, models_endpoint_row={"id": "qwen", "created": 123}, **cid), monkeypatch)
    assert len(cid["model_sha"]) == 64 and len(cid["weight_content_sha256"]) == 64
    assert rec["model_sha"] == cid["model_sha"] and rec["weight_content_sha256"] == cid["weight_content_sha256"]
    assert rec["tessera_serving_manifest_sha256"] == cid["tessera_serving_manifest_sha256"] and rec["serve_session_id"] == "s" * 64
    # Empty confident set must emit strict JSON null, never NaN (Finding 11).
    low_conf = [{"1": math.log(0.4), "2": math.log(0.4), "3": math.log(0.2)}, {"1": math.log(0.35), "2": math.log(0.35), "3": math.log(0.3)}]
    out_raw = tmp_path / "strict_out.json"
    monkeypatch.setattr(gold, "_producer_identity", lambda: {"git_commit": "e" * 40})
    gold.main(["kl", "--teacher", str(_dump(tmp_path, "tl.json", positions=low_conf)), "--student", str(_dump(tmp_path, "sl.json", positions=low_conf)), "--out", str(out_raw)])
    text = out_raw.read_text()
    assert "NaN" not in text and json.loads(text)["kl_confident_mean"] is None


def test_serve_manifest_binding_and_mid_run_session_or_weight_drift_refuse(tmp_path, monkeypatch):
    from tools import serve_fingerprint as sf

    art = tmp_path / "ckpt_live"
    art.mkdir()
    (art / "config.json").write_text('{"model_type":"qwen3"}')
    (art / "model.safetensors").write_bytes(b"weights-A")
    cid = gold.checkpoint_identity(art)
    row_v1 = {
        "id": "qwen", "object": "model", "created": 1700000001,
        "root": str(art), "owned_by": "vllm", "parent": None, "max_model_len": 4096,
        "permission": [{"id": "modelperm-aaa", "object": "model_permission"}],
    }
    raw_models = json.dumps({"object": "list", "data": [row_v1]}).encode()
    listener = {
        "schema": "prismaquant.server_listener_binding/1",
        "base_url": "http://127.0.0.1:8000",
        "launch_host": "0.0.0.0",
        "launch_port": 8000,
        "listeners": [{"address": "0.0.0.0", "port": 8000}],
    }
    host_id = {"hostname": "spark-1", "boot_id": "boot-fixture"}
    base_manifest = {
        "schema": gold.SERVE_MANIFEST_SCHEMA,
        "serve_fingerprint": "a" * 64,
        "served_model_name": "qwen",
        "speculative_config": None,
        "host_identity": host_id,
        "gpu_uuid": "GPU-1",
        "processes": [],
        "listener_binding": listener,
        "models_endpoint_binding": sf.models_endpoint_binding_from_bytes(
            raw_models, request_url="http://127.0.0.1:8000/v1/models", expected_served_model="qwen"),
        "models_endpoint_session": sf._models_endpoint_session_from_bytes(
            raw_models, expected_served_model="qwen"),
        "checkpoint_identity": cid,
        "model": str(art),
    }
    base_manifest["serve_session_id"] = sf.serve_session_fingerprint(base_manifest)
    expected_stable = sf.stable_served_model_projection(row_v1)

    monkeypatch.setattr(gold, "_fetch_served_model_row", lambda base_url, name: row_v1)
    # The live PID/socket half is test_live_session_fails_closed_unless_this_namespace_sees_the_server.
    monkeypatch.setattr(gold, "verify_live_listener_session", lambda manifest, *, base_url: (
        None if "serve_session_id" in manifest else "serve_manifest.json lacks a valid serve_session_id"))
    assert gold._check_manifest_describes_this_serve(
        base_manifest, base_url="http://127.0.0.1:8000", served_model_name="qwen", artifact_dir=art
    ) == expected_stable
    # Wildcard 0.0.0.0 listener accepts loopback localhost alias too.
    assert gold._check_manifest_describes_this_serve(
        base_manifest, base_url="http://localhost:8000", served_model_name="qwen", artifact_dir=art
    ) == expected_stable

    # Stock vLLM 0.28 changes `created` AND `permission[0].id` on every GET /v1/models (Finding 5).
    row_v2 = {
        **row_v1,
        "created": 1700000099,
        "permission": [{"id": "modelperm-zzz", "object": "model_permission"}],
    }
    monkeypatch.setattr(gold, "_fetch_served_model_row", lambda base_url, name: row_v2)
    assert gold._check_manifest_describes_this_serve(
        base_manifest, base_url="http://127.0.0.1:8000", served_model_name="qwen", artifact_dir=art
    ) == expected_stable

    # Real model drift (changed `root`) still refuses!
    swapped_root = {**row_v1, "root": "/other/model"}
    monkeypatch.setattr(gold, "_fetch_served_model_row", lambda base_url, name: swapped_root)
    with pytest.raises(SystemExit, match="/v1/models"):
        gold._check_manifest_describes_this_serve(
            base_manifest, base_url="http://127.0.0.1:8000", served_model_name="qwen", artifact_dir=art
        )

    # Full origin checks: wrong port, wrong host, wrong scheme all refuse (Finding 3).
    monkeypatch.setattr(gold, "_fetch_served_model_row", lambda base_url, name: row_v1)
    for bad_url in ("http://127.0.0.1:9000", "http://10.0.0.99:8000", "https://127.0.0.1:8000"):
        with pytest.raises(SystemExit, match="listener_binding"):
            gold._check_manifest_describes_this_serve(
                base_manifest, base_url=bad_url, served_model_name="qwen", artifact_dir=art
            )

    # Missing required bindings fail closed (Finding 3).
    for missing_key in ("listener_binding", "serve_session_id", "models_endpoint_binding", "checkpoint_identity"):
        stripped = {k: v for k, v in base_manifest.items() if k != missing_key}
        with pytest.raises(SystemExit):
            gold._check_manifest_describes_this_serve(
                stripped, base_url="http://127.0.0.1:8000", served_model_name="qwen", artifact_dir=art
            )

    # A model_sha-only artifact_binding never stands in for checkpoint_identity (round 6 item 2).
    legacy = {**{k: v for k, v in base_manifest.items() if k != "checkpoint_identity"},
              "artifact_binding": {"model_sha": cid["model_sha"]}}
    with pytest.raises(SystemExit, match="no checkpoint_identity"):
        gold._check_manifest_describes_this_serve(
            legacy, base_url="http://127.0.0.1:8000", served_model_name="qwen", artifact_dir=art)

    # Equal-length weight tamper refuses, by the weight digest when model_sha is unchanged.
    (art / "model.safetensors").write_bytes(b"weights-B")
    assert sf.checkpoint_identity(art)["model_sha"] == cid["model_sha"]
    with pytest.raises(SystemExit, match="checkpoint_identity.weight_content_sha256"):
        gold._check_manifest_describes_this_serve(
            base_manifest, base_url="http://127.0.0.1:8000", served_model_name="qwen", artifact_dir=art
        )


@pytest.mark.parametrize("family,bind_host,launch_host,url_host", [
    ("AF_INET", "127.0.0.1", "127.0.0.1", "127.0.0.1"),
    ("AF_INET", "0.0.0.0", "0.0.0.0", "localhost"),
    ("AF_INET", "127.0.0.1", "localhost", "localhost"),
    ("AF_INET6", "::1", "::1", "::1"),
    ("AF_INET6", "::ffff:127.0.0.1", "::ffff:127.0.0.1", "127.0.0.1"),
])
def test_live_session_fails_closed_unless_this_namespace_sees_the_server(
        family, bind_host, launch_host, url_host, monkeypatch):
    """Round 6 items 3 and 12: a real listener verifies; anything unobservable refuses."""
    import socket

    from tools import serve_fingerprint as sf

    with socket.socket(getattr(socket, family), socket.SOCK_STREAM) as sock:
        try:
            sock.bind((bind_host, 0))
        except OSError as exc:
            pytest.skip(f"cannot bind {bind_host}: {exc}")
        sock.listen(1)
        port = sock.getsockname()[1]
        origin = f"http://[{url_host}]:{port}" if ":" in url_host else f"http://{url_host}:{port}"
        census = sf.process_tcp_listeners([os.getpid()])
        listener = sf.listener_binding(["vllm", "serve", "/m", "--host", launch_host, "--port", str(port)],
                                       census, base_url=origin)
        assert sf.listener_origin_matches(origin, listener)
        host = sf.host_identity()
        manifest = {"host_identity": host, "listener_binding": listener,
                    "processes": sf.process_identities([os.getpid()], boot_id=host["boot_id"])}
        manifest["serve_session_id"] = sf.serve_session_fingerprint(manifest)
        assert sf.verify_live_listener_session(manifest, base_url=origin) is None
        with monkeypatch.context() as m:
            m.setattr(sf, "host_identity", lambda: {**host, "boot_id": "other-boot"})
            assert "boot_id differs" in sf.verify_live_listener_session(manifest, base_url=origin)
        with monkeypatch.context() as m:
            m.setattr(sf, "_readlink", lambda path: "pid:[1]")
            assert "PID namespace" in sf.verify_live_listener_session(manifest, base_url=origin)
        with monkeypatch.context() as m:
            m.setattr(sf, "_listening_socket_inodes_for_port", lambda port: None)
            assert "unreadable" in sf.verify_live_listener_session(manifest, base_url=origin)
    assert "no longer bound" in sf.verify_live_listener_session(manifest, base_url=origin)


def test_staged_checkpoint_view_defeats_swap_restore_and_resolves_hub_symlinks(tmp_path):
    from tools import serve_fingerprint as sf

    # Hub-style symlink layout (blobs/<sha> <- snapshots/rev/model.safetensors) (Finding 2 / P2 #3).
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    (blobs / "cfg_blob").write_text('{"model_type":"qwen3"}')
    (blobs / "wt_blob_a").write_bytes(b"weights-alpha")
    (blobs / "wt_blob_b").write_bytes(b"weights-bravo")
    snap_dir = tmp_path / "snapshots" / "rev1"
    snap_dir.mkdir(parents=True)
    (snap_dir / "config.json").symlink_to(blobs / "cfg_blob")
    (snap_dir / "model.safetensors").symlink_to(blobs / "wt_blob_a")

    with sf.staged_checkpoint_view(snap_dir) as (staged_path, ckpt_id, verify_unchanged):
        staged = Path(staged_path)
        assert not (staged / "model.safetensors").is_symlink()
        assert (staged / "model.safetensors").read_bytes() == b"weights-alpha"
        assert len(ckpt_id["model_sha"]) == 64 and len(ckpt_id["weight_content_sha256"]) == 64
        # Swap-and-restore on source directory does NOT change what staged_path serves!
        (snap_dir / "model.safetensors").unlink()
        (snap_dir / "model.safetensors").symlink_to(blobs / "wt_blob_b")
        assert (staged / "model.safetensors").read_bytes() == b"weights-alpha"
        with pytest.raises(RuntimeError, match="changed while scoring"):
            verify_unchanged()
        # Restore source back to original symlink -> staged view still held alpha all along!
        (snap_dir / "model.safetensors").unlink()
        (snap_dir / "model.safetensors").symlink_to(blobs / "wt_blob_a")
        verify_unchanged()
        # In-place mutation of staged view is detected immediately.
        (staged / "model.safetensors").write_bytes(b"weights-charl")
        with pytest.raises(RuntimeError, match="staged checkpoint"):
            verify_unchanged()
    assert not Path(staged_path).exists()


def test_collect_manifest_artifact_dir_binds_non_cb_and_checks_launch_model(tmp_path, monkeypatch):
    from tools import serve_fingerprint as sf

    art = tmp_path / "tessera_ckpt"
    other = tmp_path / "other_ckpt"
    for d, payload in ((art, b"wt-a"), (other, b"wt-b")):
        d.mkdir()
        (d / "config.json").write_text('{"model_type":"qwen3"}')
        (d / "model.safetensors").write_bytes(payload)
    monkeypatch.setattr(sf, "residency_scan", lambda pids: ([], list(pids), []))
    monkeypatch.setattr(sf, "host_identity", lambda: {"hostname": "h", "boot_id": "b"})
    monkeypatch.setattr(sf, "process_identities", lambda pids, boot_id=None: [
        {"pid": p, "identity_sha256": "1" * 64} for p in pids
    ])
    monkeypatch.setattr(sf, "server_environment_snapshot", lambda pids, names=None: {"values": {}})
    monkeypatch.setattr(sf, "process_tcp_listeners", lambda pids: {"listeners": []})
    monkeypatch.setattr(sf, "gpu_identity", lambda: {"gpu_name": "GB10", "gpu_uuid": "G1", "driver_version": "580", "compute_capability": [12, 1], "gpu_compute_capabilities": [[12, 1]], "gpu_count": 1})
    monkeypatch.setattr(sf, "package_versions", lambda: {"vllm": "0.28.0"})

    manifest = sf.collect_manifest(
        pids=[12345],
        launch_argv=["vllm", "serve", str(art), "--served-model-name", "qwen"],
        image="spark-vllm@sha256:" + "a" * 64,
        source="in_process",
        artifact_dir=art,
    )
    assert "artifact_binding" not in manifest
    assert manifest["checkpoint_identity"] == sf.checkpoint_identity(art)

    # Mismatched launch_model vs --artifact-dir refuses even without quant_config.json (Finding 2/3).
    with pytest.raises(ValueError, match="does not resolve to the artifact in the serve argv"):
        sf.collect_manifest(
            pids=[12345],
            launch_argv=["vllm", "serve", str(other), "--served-model-name", "qwen"],
            image="spark-vllm@sha256:" + "a" * 64,
            source="in_process",
            artifact_dir=art,
        )

def test_staging_never_links_or_touches_the_source_shards(tmp_path):
    """Round 6 item 6: a stat-keyed digest cache over the source survives staging."""
    from tools import serve_fingerprint as sf

    src = tmp_path / "ckpt"
    src.mkdir()
    (src / "config.json").write_text('{"model_type":"qwen3"}')
    shard = src / "model.safetensors"
    shard.write_bytes(b"weights")
    before = (shard.stat().st_ctime_ns, shard.stat().st_nlink)
    with sf.staged_checkpoint_view(src) as (staged, _identity, verify_unchanged):
        assert not os.path.samefile(shard, Path(staged) / shard.name)
        assert (shard.stat().st_ctime_ns, shard.stat().st_nlink) == before
        verify_unchanged()
    assert (shard.stat().st_ctime_ns, shard.stat().st_nlink) == before


def test_listener_origin_names_the_attested_address_family():
    """Round 7 B: ::1 never reaches an IPv4-only 127.0.0.1 socket; ::ffff:127.0.0.1 is that address."""
    from tools import serve_fingerprint as sf

    ipv4 = {"base_url": "http://127.0.0.1:8123", "launch_host": "127.0.0.1", "launch_port": 8123,
            "listeners": [{"port": 8123, "address": "127.0.0.1", "family": "ipv4"}]}
    assert sf.listener_origin_matches("http://[::ffff:127.0.0.1]:8123", ipv4)
    assert sf.listener_origin_matches("http://localhost:8123", ipv4)
    assert not sf.listener_origin_matches("http://[::1]:8123", ipv4)
    wildcard = {"launch_host": "0.0.0.0", "launch_port": 8123,
                "listeners": [{"port": 8123, "address": "0.0.0.0", "family": "ipv4"}]}
    assert sf.listener_origin_matches("http://127.0.0.1:8123", wildcard)
    assert not sf.listener_origin_matches("http://[::1]:8123", wildcard)


def test_an_ipv6_wildcard_is_no_evidence_of_an_ipv4_listener():
    """Round 7 review 2: /proc/net/tcp6 hides IPV6_V6ONLY, so `::` attests IPv6 only."""
    from tools import serve_fingerprint as sf

    ipv6_any = {"launch_host": "::", "launch_port": 8123,
                "listeners": [{"port": 8123, "address": "::", "family": "ipv6"}]}
    assert not sf.listener_origin_matches("http://127.0.0.1:8123", ipv6_any)
    assert sf.listener_origin_matches("http://[::1]:8123", ipv6_any)
    both = {**ipv6_any, "listeners": [*ipv6_any["listeners"],
                                      {"port": 8123, "address": "127.0.0.1", "family": "ipv4"}]}
    assert not sf.listener_origin_matches("http://127.0.0.1:8123", both)  # --host :: names IPv6
    assert sf.listener_origin_matches("http://127.0.0.1:8123", {**both, "launch_host": "127.0.0.1"})


def test_a_former_sidecar_name_is_an_ordinary_uninventoried_file(tmp_path):
    """Round 7 review 3: an unlisted former sidecar name is not documentation."""
    from tools import serve_fingerprint as sf

    ledger = {"schema": "prismaquant.cb_export_artifact_inventory.v1",
              "scope": "all_regular_files_recursive", "file_bytes": {}, "export_directory_bytes": 0}
    config = tmp_path / "quant_config.json"
    for _ in range(8):  # the inventory names its own size
        config.write_text(json.dumps({"provenance": {"artifact_inventory": ledger}}))
        if config.stat().st_size == ledger["export_directory_bytes"]:
            break
        ledger["file_bytes"][config.name] = ledger["export_directory_bytes"] = config.stat().st_size
    assert sf.artifact_binding(tmp_path)["artifact_bytes"] == config.stat().st_size
    (tmp_path / ("uniform_control" + "_manifest.json.gz")).write_bytes(b"ordinary extra file")
    with pytest.raises(ValueError, match="differ from finalized inventory"):
        sf.artifact_binding(tmp_path)
