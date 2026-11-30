"""Real compare/CLI finite-input admission, with actual fingerprint replay."""
from __future__ import annotations

import json

import pytest

from tools import kl_ab, measure_served_gold as gold
from tools.serve_fingerprint import fingerprint, performance_stack_fingerprint


@pytest.fixture(scope="module")
def gold_records(tmp_path_factory):
    root = tmp_path_factory.mktemp("gold")
    corpus = root / "corpus.txt"
    corpus.write_text("one two three four five six seven eight")
    (root / "tokenizer.json").write_text('{"audit_fixture":true}')
    token_ids = list(range(1, 9))
    contract = gold._calibration_contract(corpus, root, token_ids, seqlen=4, n_tokens_requested=8)
    windows = gold._windows(token_ids, 4)
    scored = sum(len(window) - 1 for window in windows)
    teacher = root / "teacher-4.json"
    teacher.write_text(json.dumps({"calibration_contract": contract, "n_positions": scored}))
    common = dict(schema=gold.SERVED_KL_SCHEMA, mode="student", score_positions="all",
                  quantization="compressed-tensors", spec_decode_detected=False, seqlen=4,
                  n_samples=len(windows), n_positions=scored, n_confident=scored,
                  prompt_top_k=2, vocab_size=2, git_commit="e" * 40,
                  gold_producer_identity={"measurement_tool": gold.MEASUREMENT_TOOL, "git_commit": "e" * 40},
                  calibration_contract=contract, calibration_contract_sha256=gold._canonical_sha256(contract),
                  top1_agreement_all=1.0, top1_agreement_confident=1.0,
                  topk_coverage_mean=1.0, topk_coverage_min=1.0,
                  student_tail_model="uniform_over_untabulated_vocabulary",
                  confident_top1_probability=gold.CONFIDENT_TOP1_PROBABILITY,
                  teacher_evidence=dict(schema=gold.TEACHER_ARM_SCHEMA, artifact_dir="/teacher",
                                        serve_fingerprint="f" * 64, spec_decode_detected=False,
                                        git_commit="e" * 40, prompt_top_k=2, n_positions=scored,
                                        dump_sha256=gold.file_sha256hex(teacher)))
    arms = []
    for tag, value in (("a", 0.02), ("b", 0.01)):
        manifest = dict(schema=gold.SERVE_MANIFEST_SCHEMA, artifact_binding={"model_sha": tag * 64},
                        serve_session_id=tag * 64, image="vllm-node:latest", gpu_name="NVIDIA GB10",
                        driver_version="595.42", enforce_eager=True, quantization="compressed-tensors",
                        package_versions={"vllm": "0.21.0", "torch": "2.11.0"},
                        resident_extensions=["prismaquant/kernels/nvfp4_fused.so"],
                        launch_flags=["vllm", "serve", "<path>", "--enforce-eager"],
                        created="2026-07-30T10:00:00", model="/dqruns/a/exported",
                        launch_argv=["vllm", "serve", "/dqruns/a/exported", "--enforce-eager"],
                        processes=[{"pid": 1, "cmdline": "vllm serve"}])
        manifest["performance_stack_fingerprint"] = performance_stack_fingerprint(manifest)
        manifest["serve_fingerprint"] = fingerprint(manifest)
        record = dict(common, model=f"/artifact-{tag}", serve_manifest=manifest,
                      serve_fingerprint=manifest["serve_fingerprint"],
                      kl_confident_mean=value, kl_mean=value, kl_max=value)
        assert fingerprint(record["serve_manifest"]) == record["serve_fingerprint"]
        arms.append(json.dumps(record))
    return tuple(arms)


@pytest.fixture
def records(gold_records):
    return tuple(map(json.loads, gold_records))


@pytest.mark.parametrize("entrypoint", ["compare", "cli"])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")],
                         ids=["nan", "positive_infinity", "negative_infinity"])
def test_explicit_nonfinite_gold_metric_never_reports_a_successful_delta(
    tmp_path, capsys, records, entrypoint, invalid,
):
    a, b = records
    b["kl_confident_mean"] = invalid
    if entrypoint == "compare":
        code, lines = kl_ab.compare(a, b, metric="kl_confident_mean")
        text = "\n".join(lines)
    else:
        paths = [tmp_path / "a.json", tmp_path / "b.json"]
        for path, record in zip(paths, (a, b)):
            path.write_text(json.dumps(record, allow_nan=True))
        before = [path.read_bytes() for path in paths]
        code = kl_ab.main([*(str(path) for path in paths), "--metric", "kl_confident_mean"])
        text = capsys.readouterr().out
        assert [path.read_bytes() for path in paths] == before
    assert "INVALID ATTESTATION" not in text, text
    assert code == 3, text
    assert "delta (" not in text, text


def test_finite_zero_metric_remains_a_valid_comparison(records):
    a, b = records
    b["kl_confident_mean"] = 0.0
    code, lines = kl_ab.compare(a, b, metric="kl_confident_mean")
    assert code == 0, "\n".join(lines)
    assert "delta (" in "\n".join(lines)


def test_automatic_metric_selection_already_avoids_a_nonfinite_preferred_value(tmp_path, capsys, records):
    a, b = records
    b["kl_confident_mean"] = float("nan")
    paths = [tmp_path / "a.json", tmp_path / "b.json"]
    for path, record in zip(paths, (a, b)):
        path.write_text(json.dumps(record, allow_nan=True))
    assert kl_ab.main([*(str(path) for path in paths)]) == 0
    assert "metric: kl_mean" in capsys.readouterr().out
