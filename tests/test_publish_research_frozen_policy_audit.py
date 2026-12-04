from __future__ import annotations

from pathlib import Path

import pytest
from graph_lane_fixtures import synthetic_graph_lane

from prismaquant import shipcard, shipcard_slots as slots, validate_quantized_model as validation
from tests.graph_receipt_fixtures import graph_fixture
from tools import publish_artifact as publisher

pytestmark = pytest.mark.usefixtures("synthetic_graph_lane")
REPO_ID = "rdtand/test-artifact"
BASE_URL = "http://127.0.0.1:8000"
SERVED_MODEL = "probe-artifact"


@pytest.fixture(scope="module")
def publication_license():
    assert (Path.cwd() / "tools").is_dir(), "publisher audit requires the full checkout"
    template = (Path(__file__).resolve().parents[1] / "licenses"
                / "PRISMAQUANT-WEIGHTS-LICENSE-1.0.md").read_text()
    summary = template[template.index("> **TL;DR.**"):].split("\n\n", 1)[0]
    readme = (
        "---\nlicense: other\nlicense_name: prismaquant-weights-license-1.0\n"
        f"license_link: https://huggingface.co/{REPO_ID}/blob/main/LICENSE\n"
        f"---\n\n# Test artifact\n\n{summary}\n"
    )
    return template.replace("<repository>", REPO_ID.split("/")[1]), readme


@pytest.fixture
def publication_fixture(tmp_path, publication_license, ship_gate_contract):
    artifact = tmp_path / "exported"
    artifact.mkdir()
    license_text, readme = publication_license
    (artifact / "LICENSE").write_text(license_text)
    (artifact / "README.md").write_text(readme)
    (artifact / "config.json").write_text('{"model_type": "qwen3"}')
    (artifact / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    card = shipcard.open_shipcard(artifact, build={"achieved_bpp": {"value": 4.75}})
    record_fields = dict(passed=True, model_sha=card["model_sha"], git_commit="a" * 40)
    names, threshold_items = ship_gate_contract
    measured = {
        "perplexity": {"passed": True, "perplexity": 8.33, "mean_nll_per_tok": 2.12,
                       "max_nll_per_tok": 4.50, "n_tokens": 8192, "spec_decode_detected": False},
        "boundary_behavior": {"passed": True, "endpoint": slots.BOUNDARY_ENDPOINT,
                              "request_schema": slots.BOUNDARY_REQUEST_SCHEMA,
                              "response_schema": slots.BOUNDARY_RESPONSE_SCHEMA,
                              "n_prompts": 5, "reps": slots.DEFAULT_BOUNDARY_REPS,
                              "n_generations": 5 * slots.DEFAULT_BOUNDARY_REPS, "n_defects": 0,
                              "temperature": slots.DEFAULT_BOUNDARY_TEMPERATURE,
                              "max_defects": validation.DEFAULT_MAX_BOUNDARY_DEFECTS,
                              "max_tokens": validation.DEFAULT_BOUNDARY_MAX_TOKENS,
                              "defects_by_kind": dict.fromkeys(validation.BOUNDARY_DEFECTS, 0),
                              "failing_examples": []},
    }
    graph, _ = graph_fixture(artifact, model_sha=card["model_sha"])
    card["slots"]["native_export.graph"] = graph
    card["slots"]["native_export.eager"] = slots.make_record(
        slot="native_export.eager", tool="validate_native_export.py",
        metrics={"arm": "eager", "generated_chars": 128, "enforce_eager": True,
                 "max_new_tokens": 16}, detail="eager smoke", **record_fields)
    card["slots"]["ship_gate"] = slots.make_record(
        slot="ship_gate", tool="validate_quantized_model.py",
        metrics={name: measured.get(name, {"passed": True}) for name in names},
        detail="; ".join(f"{name}=pass" for name in sorted(names)),
        spec_decode_detected=False, **record_fields,
        extra={"base_url": BASE_URL, "served_model_name": SERVED_MODEL,
               "thresholds": dict(threshold_items), "model_sha_source": str(artifact)})
    for slot, metrics in {
        "gold.kl": {"kl_mean": 0.0151, "kl_confident_mean": 0.0143, "n_positions": 4088,
                    "n_samples": 8, "seqlen": 512, "score_positions": "all"},
        "gold.ppl": {"ppl": 8.33, "mean_nll": 2.12, "n_tokens_scored": 8192},
    }.items():
        card["slots"][slot] = slots.make_record(
            slot=slot, tool="test", metrics=metrics, spec_decode_detected=False,
            serve_fingerprint="f" * 64, **record_fields)
    digests = slots.checkpoint_digest_fields(shipcard.snapshot_checkpoint_identity(artifact, card=card))
    for record in card["slots"].values():
        if record:
            record.update(digests)
    card["updated"] = card["created"]
    shipcard.write_shipcard(artifact / shipcard.SHIPCARD_FILENAME, card)
    return artifact


@pytest.fixture(scope="module")
def ship_gate_contract():
    def refuse(*args, **kwargs):
        raise ConnectionRefusedError

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(validation, "_health_ok", lambda _: True)
        patch.setattr(validation, "_get_text", refuse)
        patch.setattr(validation, "_post_json", refuse)
        report = validation.run_validation(BASE_URL, SERVED_MODEL)
    return tuple(check.name for check in report.checks), tuple(report.thresholds.items())


@pytest.mark.parametrize("standing", ["ordinary", "research_initial", "research_after_preflight"])
def test_frozen_publication_replays_research_standing(publication_fixture, monkeypatch, capsys, standing):
    artifact = publication_fixture
    path = artifact / shipcard.SHIPCARD_FILENAME
    assert publisher.check_shipcard(artifact, path)[1] == []
    observations = []

    def mark_research():
        card = shipcard.load_shipcard(path)
        card["build"]["research_only"] = True
        shipcard.write_shipcard(path, card)

    if standing == "research_initial":
        mark_research()
    real_observer = publisher._print_bpp_claim_with_control

    def observe(card, root):
        real_observer(card, root)
        observations.append(card["build"].get("research_only"))
        if standing == "research_after_preflight":
            assert observations == [None]
            mark_research()

    monkeypatch.setattr(publisher, "_print_bpp_claim_with_control", observe)
    result = publisher.main([str(artifact), "--repo-id", REPO_ID, "--dry-run"])
    captured = capsys.readouterr()

    if standing == "ordinary":
        assert result == 0
        assert "frozen snapshot VERIFIED" in captured.out
    else:
        assert result == 1, captured.out + captured.err
        assert "research_only" in captured.err
        assert "frozen snapshot VERIFIED" not in captured.out
    assert "forced_unverified" not in shipcard.load_shipcard(path)
