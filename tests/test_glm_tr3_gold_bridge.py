"""New measured TR3 records interoperate; retained raw output is never upgraded."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import glm_tr3_full_vocab as domain
from experiments import measure_glm_tr3_vllm as served
from prismaquant import release_receipts, shipcard, shipcard_cli, shipcard_slots
from prismaquant.measurement_fidelity import tr3_kl_fidelity

BASE_ARGS = ("--model", "m", "--candidate-digest-cache", "c", "--panel", "p", "--teacher", "t",
             "--teacher-sha256", "a" * 64, "--serve-image", "img@sha256:" + "b" * 64,
             "--output", "o", "--kv-cache-dtype", "auto", "--expected-kv-cache-dtype", "auto")


def _artifact(root, *, name="exported", weight_bytes=b"weights"):
    model = root / name
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "qwen3"}')
    (model / "model-00001-of-00001.safetensors").write_bytes(weight_bytes)
    return model


def _open_card(model):
    shipcard.open_shipcard(model, build={"achieved_bpp": {"value": 4.75}})
    return model / shipcard.SHIPCARD_FILENAME


def _signed_serve_manifest(*, image="img@sha256:" + "b" * 64, **extra):
    manifest = {
        "schema": "prismaquant.serve_manifest/1",
        "image": image,
        "gpu_name": "NVIDIA GB10",
        "gpu_uuid": "GPU-fixture",
        "gpu_count": 1,
        "driver_version": "580.00",
        "compute_capability": [12, 1],
        "gpu_compute_capabilities": [[12, 1]],
        "package_versions": {"vllm": "0.28.0"},
        "resident_extensions": [],
        "residency_readable": True,
        "normalized_performance_argv": ["vllm", "serve", "<arm-model>"],
        "native_extension_status": list(shipcard_slots.expected_native_extension_status([]).values()),
        **extra,
    }
    manifest["performance_stack_fingerprint"] = shipcard_slots._performance_stack_fingerprint(manifest)
    manifest["serve_fingerprint"] = shipcard_slots._serve_manifest_fingerprint(manifest)
    return manifest


def _completed_result():
    fidelity = tr3_kl_fidelity(vocab_size=served.VOCAB_SIZE, n_windows=served.WINDOW_COUNT,
                              seqlen=served.CONTEXT_LENGTH)
    calibration = {"schema": "prismaquant.glm_tr3_gold_calibration.v1",
                   "panel_sha256": served.PANEL_SHA256, "teacher_sha256": "a" * 64}
    return {"schema": "prismaquant.glm_tr3_full_vocabulary_kl/1", "passed": True,
            "measurement_fidelity": fidelity, "calibration_contract": calibration,
            "calibration_contract_sha256": served.canonical_sha256(calibration),
            "teacher_source_execution": {"fixture": True},
            "runtime_binding": {"teacher_sha256": "a" * 64,
                                "producer_identity": {"gold_source": {"tools": {
                                    "git_commit": "b" * 40, "git_dirty": False}}}},
            "serve_manifest": _signed_serve_manifest(),
            "summary": {"mean": 0.125, "windows": [
                {"window_id": f"final-{index:04d}", "positions": served.CONTEXT_LENGTH - 1}
                for index in range(served.WINDOW_COUNT)]}}


def test_supported_tr3_cli_can_request_a_producer_gold_record(monkeypatch):
    seen = {}
    monkeypatch.setattr(served, "measure", lambda args: seen.update(vars(args)))
    monkeypatch.setattr(sys, "argv", ["measure", *BASE_ARGS,
                                     "--gold-record-out", "records/gold.kl.json"])
    served.main()
    assert seen["gold_record_out"] == "records/gold.kl.json"


def test_qualification_only_cli_refuses_a_gold_output_before_measure(monkeypatch):
    monkeypatch.setattr(served, "measure", lambda args: pytest.fail("launched qualification"))
    monkeypatch.setattr(sys, "argv", ["measure", *BASE_ARGS, "--qualify-hook",
                                     "--gold-record-out", "records/gold.kl.json"])
    with pytest.raises(SystemExit):
        served.main()


def test_new_producer_record_interoperates_without_closing_other_slots(tmp_path):
    model = _artifact(tmp_path)
    card = _open_card(model)
    records = tmp_path / "records"
    records.mkdir()
    window = tmp_path / "window.json"
    window.write_text(json.dumps({"schema": "prismaquant.pact_u4.arm/1",
                                 "artifact": str(model), "phases": {}, "kl": {}}))
    record = served._tr3_gold_record(
        _completed_result(), model_sha=shipcard.compute_model_sha(model), model=model,
        spec_decode_detected=False)
    (records / "gold.kl.json").write_text(json.dumps(record))
    before = card.read_bytes()
    report = release_receipts.ingest_receipts(card, window=window, records_dir=records)
    assert report["preflight_problems"] == []
    assert report["prepared_slots"] == ["gold.kl"]
    assert card.read_bytes() == before
    report = release_receipts.ingest_receipts(card, window=window, records_dir=records, apply=True)
    assert report["applied_slots"] == ["gold.kl"]
    assert shipcard.load_shipcard(card)["slots"]["gold.kl"] == record
    assert report["problems"]  # Other independent release gates remain missing.
    assert not (model / "serve_manifest.json").exists()


@pytest.mark.parametrize("damage", ["legacy", "qualification", "partial", "positions", "dirty"])
def test_no_legacy_or_incomplete_measurement_can_mint_the_new_record(damage):
    result = _completed_result()
    if damage == "legacy":
        result.pop("measurement_fidelity")
    elif damage == "qualification":
        result["schema"] = "prismaquant.glm_tr3_hook_qualification/1"
    elif damage == "partial":
        result["summary"]["windows"].pop()
    elif damage == "positions":
        result["summary"]["windows"][0]["positions"] -= 1
    else:
        result["runtime_binding"]["producer_identity"]["gold_source"]["tools"]["git_dirty"] = True
    with pytest.raises(ValueError):
        served._tr3_gold_record(result, model_sha="d" * 64, model="fixture",
                                spec_decode_detected=False)


@pytest.mark.parametrize("spec", [None, True, 0])
def test_gold_record_does_not_infer_disabled_speculation(spec):
    with pytest.raises(ValueError, match="actually observed"):
        served._tr3_gold_record(_completed_result(), model_sha="d" * 64,
                                model="fixture", spec_decode_detected=spec)


def test_uniform_control_cli_preserves_the_producer_gold_record(tmp_path, monkeypatch):
    model = _artifact(tmp_path)
    card = _open_card(model)
    control = _artifact(tmp_path, name="control", weight_bytes=b"other weights")
    arm = served._tr3_gold_record(
        _completed_result(), model_sha=shipcard.compute_model_sha(control), model=control,
        spec_decode_detected=False)
    arm_path = tmp_path / "control-gold.json"
    arm_path.write_text(json.dumps(arm))
    block_path = tmp_path / "block.json"
    block_path.write_text(json.dumps({"verdict": {"measured": True}}))
    captured = {}

    def construct(**kwargs):
        captured.update(copy.deepcopy(kwargs))
        return shipcard_slots.make_record(slot="uniform_control", tool="fixture", passed=False,
                                    model_sha=shipcard.compute_model_sha(model))

    monkeypatch.setattr(shipcard_cli, "make_uniform_control_record", construct)
    monkeypatch.setattr(shipcard_cli, "uniform_control_summary",
                        lambda *args, **kwargs: {"detail": "fixture"})
    shipcard_cli.main(["fill-control", str(card), "--control-block", str(block_path),
                       "--control-record", str(arm_path), "--control-model-dir", str(control)])
    assert captured["control_arm"] == arm


@pytest.mark.parametrize("damage", ["schema", "slot", "missing_schema", "identity", "spec", "count"])
def test_control_producer_record_refuses_drift_without_writing(tmp_path, damage):
    model = _artifact(tmp_path)
    card = _open_card(model)
    result = served._tr3_gold_record(
        _completed_result(), model_sha=shipcard.compute_model_sha(model), model=model,
        spec_decode_detected=False)
    if damage == "schema":
        result["measurement_schema"] = "forged"
    elif damage == "slot":
        result["slot"] = "gold.ppl"
    elif damage == "missing_schema":
        result.pop("measurement_schema")
    elif damage == "identity":
        result["model_sha"] = "0" * 64
    elif damage == "spec":
        result["spec_decode_detected"] = None
    else:
        result["metrics"].pop("n_positions")
        result["metrics"].pop("n_samples")
    arm = tmp_path / "control.json"
    arm.write_text(json.dumps(result))
    block = tmp_path / "block.json"
    block.write_text(json.dumps({"verdict": {"measured": True}}))
    before = card.read_bytes()
    assert shipcard_cli.main(["fill-control", str(card), "--control-block", str(block),
                              "--control-record", str(arm), "--control-model-dir", str(model)]) == 2
    assert card.read_bytes() == before


@pytest.mark.parametrize("alias", ["result", "qualification", "existing"])
def test_gold_output_cannot_overwrite_prior_evidence_or_other_outputs(tmp_path, alias):
    output, qualification, gold = (tmp_path / name for name in ("result", "qualification", "gold"))
    if alias == "result":
        gold = output
    elif alias == "qualification":
        gold = qualification
    else:
        gold.write_bytes(b"prior evidence")
    args = SimpleNamespace(gold_record_out=str(gold), output=str(output), qualify_hook=False,
                           qualify_then_score=str(qualification))
    with pytest.raises(ValueError, match="output|distinct"):
        served.measure(args)


class _FakeLLM:
    """Return capture reports from two TP ranks in a CPU test."""

    _window_kl = (0.25,) * (served.CONTEXT_LENGTH - 1)

    def __init__(self):
        self.generated = 0
        self.removed = False

    def apply_model(self, fn):
        if fn is served.remove_capture:
            self.removed = True
            return [True, True]
        if fn.func is served.install_capture:
            return [{"rank": rank, "world_size": 2, "attention_runtime": [{
                "module": "layers.0.self_attn.indexer",
                "backend": "vllm.v1.attention.backends.mla.indexer.DeepseekV32IndexerBackend",
                "allocated_kv_cache": {"dtype": "torch.uint8", "shape": [7, 64, 132],
                                       "device": "cuda:0"},
            }]} for rank in (1, 0)]
        if fn.func is served.route_diagnostics:
            return [{"rank": rank, "exl3": None} for rank in (0, 1)]
        if fn.func is served.arm_capture:
            return [{"rank": rank, "teacher_resident": rank == 0} for rank in (0, 1)]
        if fn.func is served.finish_capture:
            rows, vocab = served.CONTEXT_LENGTH - 1, served.VOCAB_SIZE
            common = {"world_size": 2, "window_id": fn.keywords["window_id"],
                      "logits_layout": "legacy_single"}
            return [dict(common, rank=0, calls=[(1, vocab), (rows, vocab)], values=self._window_kl),
                    dict(common, rank=1, calls=[None, None], values=None)]
        raise AssertionError(f"unexpected apply_model call {fn}")

    def collective_rpc(self, fn, kwargs=None):
        return [{"rank": 1}, {"rank": 0}]

    def generate(self, prompts, params, use_tqdm=False):
        self.generated += 1
        return [SimpleNamespace(prompt_token_ids=list(prompts[0]["prompt_token_ids"]))]


@pytest.mark.parametrize("damage", [None, "artifact_drift", "weight_drift", "spec_drift"])
def test_actual_scorer_path_emits_a_record_only_after_its_owned_fences(monkeypatch, tmp_path, damage):
    """CPU engine/identity stand-ins, but the real scorer and ingestion owners."""
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"fixture"}')
    (model / "model.safetensors").write_bytes(b"fixture weights")
    card = _open_card(model)
    records = tmp_path / "records"
    records.mkdir()
    teacher_path = tmp_path / "teacher.json"
    args = SimpleNamespace(
        model=str(model), candidate_digest_cache="cache", panel="panel", arrays_root=None,
        teacher=str(teacher_path), teacher_sha256="a" * 64, serve_image="image@sha256:" + "b" * 64,
        output=str(tmp_path / "full.json"), gold_record_out=str(records / "gold.kl.json"),
        kv_cache_dtype="fp8_ds_mla", expected_kv_cache_dtype="fp8_ds_mla", attention_backend=None,
        kernel_config=None, quantization=None, require_exl3_diag=False, gpu_memory_utilization=.5,
        tile_rows=32, logits_layout="legacy_single", tensor_parallel_size=2, qualify_hook=False,
        qualification=None, qualification_sha256=None, qualify_then_score=str(tmp_path / "qualification.json"))
    panel = {"dataset_revision": domain.DATASET_REVISION, "reference_model": "zai-org/GLM-5.3-Flash-BF16",
             "reference_revision": domain.REFERENCE_REVISION, "tokenizer_sha256": served.TOKENIZER_SHA256,
             "windows": [{"window_id": f"final-{index:04d}", "document_id": "fixture-0", "domain": "fixture",
                          "tokens_sha256": "c" * 64, "attention_mask_sha256": "d" * 64,
                          "prediction_positions": served.CONTEXT_LENGTH - 1}
                         for index in range(served.WINDOW_COUNT)]}
    teacher = {"tokenizer_identity": {"tok": 1}, "source_execution": {"teacher": 1},
               "windows": [{"window_id": window["window_id"]} for window in panel["windows"]]}
    tokens = [(np.arange(served.CONTEXT_LENGTH),)] * served.WINDOW_COUNT
    monkeypatch.setattr(served, "load_panel", lambda *a, **k: (panel, tokens))
    monkeypatch.setattr(served, "load_teacher", lambda path, digest, panel: teacher)
    real_bound_json = served.bound_json
    monkeypatch.setattr(served, "bound_json", lambda path, digest: (
        teacher if Path(path) == teacher_path else real_bound_json(path, digest)))
    monkeypatch.setattr(served, "sha256", lambda path: served.TOKENIZER_SHA256)
    monkeypatch.setattr(served, "tokenizer_identity", lambda path: {"tok": 1})
    monkeypatch.setattr(served, "cached_checkpoint_identity", lambda path, cache: {"ckpt": 1})
    monkeypatch.setattr(served, "producer_identity", lambda: {
        "gold_source": {"tools": {"git_commit": "b" * 40, "git_dirty": False}}})
    monkeypatch.setattr(served, "refuse_if_spec_decode", lambda llm, context: False)
    monkeypatch.setattr(served, "observed_engine_configuration", lambda llm, **kw: {"observed": 1})
    monkeypatch.setattr(served, "verify_prompt_alignment", lambda output, tokens, reports: {"aligned": 1})
    engine = _FakeLLM()
    if damage == "weight_drift":
        real_gen = engine.generate

        def mutate_then_generate(*a, **k):
            (model / "model.safetensors").write_bytes(b"tampered weight")  # equal length!
            return real_gen(*a, **k)

        engine.generate = mutate_then_generate
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(
        LLM=lambda **kwargs: engine, SamplingParams=lambda **kwargs: kwargs))
    observations = []

    def manifest(**kwargs):
        observations.append(kwargs)
        assert kwargs["require_engine_descendant"] is True and "artifact_dir" not in kwargs
        assert kwargs["extra"]["runtime_binding"]["shipcard_model_sha"] == shipcard.compute_model_sha(model)
        return {"schema": "prismaquant.serve_manifest/1", "serve_fingerprint": "c" * 64}

    monkeypatch.setattr(served, "self_manifest", manifest)
    if damage == "artifact_drift":
        real_sha = shipcard.compute_model_sha
        checks = []

        def changing_sha(path):
            checks.append(path)
            return real_sha(path) if len(checks) == 1 else "0" * 64

        monkeypatch.setattr(shipcard, "compute_model_sha", changing_sha)
    elif damage == "spec_drift":
        checks = []
        monkeypatch.setattr(served, "refuse_if_spec_decode", lambda **kwargs:
                            checks.append(kwargs) or (False if len(checks) == 1 else True))
    if damage is not None:
        with pytest.raises(ValueError, match="changed while scoring"):
            served.measure(args)
        assert not Path(args.gold_record_out).exists() and not Path(args.output).exists()
        assert engine.removed
        return
    result = served.measure(args)
    record = json.loads(Path(args.gold_record_out).read_bytes())
    assert result["measurement_fidelity"]["vocabulary"] == "full"
    assert result["measurement_fidelity"]["accumulation_dtype"] == "float64"
    assert record["metrics"]["n_positions"] == 51175 and record["metrics"]["n_samples"] == 25
    assert len(record["metrics"]["weight_content_sha256"]) == 64
    assert record["runtime_binding"] == result["runtime_binding"]
    assert observations and engine.generated == 25 and engine.removed
    report = release_receipts.ingest_receipts(card, records_dir=records, apply=True)
    assert report["applied_slots"] == ["gold.kl"]
    assert shipcard.load_shipcard(card)["slots"]["gold.kl"] == record
    assert report["problems"] and not (model / "serve_manifest.json").exists()


def test_unchanged_tr3_gold_records_flow_through_fill_control_and_verify(tmp_path, monkeypatch):
    from dataclasses import replace
    from prismaquant import lane_declarations as lanes

    profile = replace(lanes.load_lane_spec("pqx"), wired_architectures=frozenset({"qwen3"}))
    monkeypatch.setattr(lanes, "declared_lane_specs", lambda: (profile,))
    cand, ctrl = _artifact(tmp_path, name="tr3-cand", weight_bytes=b"cand-weights"), _artifact(tmp_path, name="tr3-ctrl", weight_bytes=b"ctrl-weights")
    # Two 64 x 64 leaves. Each has 256 scale bytes and a four-byte marker.
    for root, prices in ((cand, [(896, 2052), (1152, 2564)]), (ctrl, [(1024, 2308)] * 2)):
        roles = [dict(tensor=f"l{i}.w.weight", rows=64, cols=64, grid="urtq1_cubic", q256=q, wire_bytes=size)
                 for i, (q, size) in enumerate(prices)]
        (root / "serving_manifest.json").write_text(json.dumps({
            "modules": {"pair": {"roles": roles}}, "totals": {"quantized_params": 8192, "wire_bytes": 4616}}))
    card = _open_card(cand)
    cand_rec = served._tr3_gold_record(_completed_result(), model_sha=shipcard.compute_model_sha(cand), model=cand, spec_decode_detected=False)
    ctrl_res = _completed_result(); ctrl_res["summary"]["mean"] = 0.25
    ctrl_rec = served._tr3_gold_record(ctrl_res, model_sha=shipcard.compute_model_sha(ctrl), model=ctrl, spec_decode_detected=False)
    shipcard.fill_slot(card, "gold.kl", cand_rec)
    ctrl_moved = tmp_path / "tr3-ctrl-renamed"
    ctrl.rename(ctrl_moved)  # registered producer survives rename via full digests!
    block = tmp_path / "block.json"
    block.write_text(json.dumps({
        "schema": "pqx.uniform_control.v1", "candidate_checkpoint": str(cand), "control_checkpoint": str(ctrl_moved),
        "match": {"candidate_bits": 36928, "control_bits": 36928, "varying_params": 8192,
                  "candidate_bpp": 4.5078125, "control_bpp": 4.5078125,
                  "slack_bits": 0, "relative_slack_ppm": 0.0, "fatter_arm": "neither", "control_is_no_larger": True,
                  "max_relative_slack": [0, 1], "byte_matched": True},
        "verdict": {"metric": "kl_vs_bf16", "measured": True, "candidate": 0.125, "control": 0.25, "candidate_over_control": 0.5,
                    "candidate_over_control_status": "finite", "beat_control": True},
    }))
    ctrl_path = tmp_path / "ctrl_tr3.json"
    ctrl_path.write_text(json.dumps(ctrl_rec))
    assert shipcard_cli.main(["fill-control", str(card), "--control-block", str(block), "--control-record", str(ctrl_path), "--control-model-dir", str(ctrl_moved)]) == 0
    assert shipcard.verify(shipcard.load_shipcard(card), model_dir=cand, required=["gold.kl", "uniform_control"]) == []
