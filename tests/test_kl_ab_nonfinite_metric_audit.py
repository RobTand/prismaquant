"""Real compare/CLI finite-input admission, with actual fingerprint replay."""
from __future__ import annotations

import json

import pytest

from tools import kl_ab


@pytest.fixture
def records():
    def arm(tag, metric, fingerprint):
        manifest = dict(
            schema="prismaquant.serve_manifest/1", artifact_binding={"model_sha": tag * 64},
            serve_session_id=tag * 64, image="vllm-node:latest", gpu_name="NVIDIA GB10",
            driver_version="595.42", enforce_eager=True, quantization="compressed-tensors",
            package_versions={"vllm": "0.21.0", "torch": "2.11.0"},
            resident_extensions=["prismaquant/kernels/nvfp4_fused.so"],
            launch_flags=["vllm", "serve", "<path>", "--enforce-eager"],
            created="2026-07-30T10:00:00", model="/dqruns/a/exported",
            launch_argv=["vllm", "serve", "/dqruns/a/exported", "--enforce-eager"],
            processes=[{"pid": 1, "cmdline": "vllm serve"}],
            performance_stack_fingerprint="79e1b26347a1cd5425a12958dc4eef2461684d4c324a183646f84f2273883375",
            serve_fingerprint=fingerprint,
        )
        contract = dict(
            schema="prismaquant.served_gold_calibration/1", corpus_path="/fixture/corpus.txt",
            corpus_sha256="62d51a1fd36f8eb32446ed41d6741ba8dba6532cdff86ab08b6d6c0c96deb6d5",
            corpus_bytes=39, add_special_tokens=False, n_tokens_requested=8, n_tokens_selected=8,
            tokenizer_files_sha256={"tokenizer.json": "feb41df1924224cc4be9ce9fb4900a0aece091c1c9c5fa51398a369979eb5e5f"},
            seqlen=4, n_windows=2, window_overlap=0,
            calib_ids_sha256="7fb9e1d1172d3b25cd376c7ab2964ba1b78362c90507c303c049e4b3950c1ba0",
        )
        return dict(
            schema="prismaquant.served_topk_kl/1", mode="student", score_positions="all",
            spec_decode_detected=False, seqlen=4, n_samples=2, n_positions=6, n_confident=6,
            prompt_top_k=2, vocab_size=2, student_tail_model="uniform_over_untabulated_vocabulary",
            confident_top1_probability=0.5, model=f"/artifact-{tag}", serve_manifest=manifest,
            serve_fingerprint=fingerprint, kl_confident_mean=metric, kl_mean=metric,
            calibration_contract=contract,
            calibration_contract_sha256="81f45aa61cdcbaf7f8cb93f2f80c87fc2777c4084d366b6c1ead09d7e3f28c9d",
            teacher_evidence=dict(
                schema="prismaquant.served_kl_teacher_arm/1", spec_decode_detected=False,
                prompt_top_k=2, n_positions=6,
                dump_sha256="738ed20f7e03f3eee52607474d631f8a652154686c840de7a7cbfacd677327bb",
            ),
        )

    return (arm("a", 0.02, "6dbe51ff10e6afffc309770f6b58b1dec8270f8e7bd860be5ce68ffa7a63bb0e"),
            arm("b", 0.01, "7180f09346e0dc2e1732189765e92f953913038e85bc86e161567be933c3648c"))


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
