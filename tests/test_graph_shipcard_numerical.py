"""Synthetic receipts checked by the external numerical owner, never GPU evidence."""
import json

import pytest

from prismaquant.shipcard import open_shipcard, verify
from tests.graph_receipt_fixtures import graph_fixture, replace_receipt


@pytest.fixture(scope="module")
def numerical_owner():
    owner = pytest.importorskip("tessera.graph_receipt")
    if not callable(getattr(owner, "population_refusal", None)):
        pytest.skip("installed graph verifier lacks the required shared population rule")
    return owner


@pytest.fixture(scope="module")
def graph_template(tmp_path_factory, numerical_owner):
    model = tmp_path_factory.mktemp("artifact")
    (model / "config.json").write_text('{"model_type":"qwen3"}')
    (model / "model.safetensors").write_bytes(b"owned tiny weights")
    card = open_shipcard(model, build={"achieved_bpp": {"value": 4.75}})
    record, receipt = graph_fixture(model, owner=numerical_owner)
    card["slots"]["native_export.graph"] = record
    return model, json.dumps([card, receipt])


@pytest.fixture
def graph_card(graph_template):
    model, payload = graph_template
    card, receipt = json.loads(payload)
    return model, card, card["slots"]["native_export.graph"], receipt


def _replace_case_receipt(tmp_path, record, receipt):
    record["metrics"]["graph_receipt_path"] = str(tmp_path / "graph-equality.json")
    replace_receipt(record, receipt)


def test_real_shared_rule_accepts_complete_synthetic_record(graph_card):
    model, card, _, _ = graph_card
    assert verify(card, model_dir=model, required=["native_export.graph"]) == []


@pytest.mark.parametrize("population", ["arms", "eager_pool"], ids=["graph", "eager"])
def test_shared_rule_refuses_truncated_population(tmp_path, graph_card, population):
    model, card, record, receipt = graph_card
    arm = receipt[population][0]
    repeat = arm["passes"][1]
    repeat["choices"] -= 1
    repeat["members"] -= 1
    _replace_case_receipt(tmp_path, record, receipt)

    assert verify(card, model_dir=model, required=["native_export.graph"]) == [
        f"native_export.graph: graph equality receipt refused: malformed population for arm "
        f"{arm['name']}: incomplete or invalid required equality passes"
    ]


@pytest.mark.parametrize("mode", ["0", "1"])
@pytest.mark.parametrize("field,value", [
    ("image", "registry/other@sha256:" + "2" * 64),
    ("model_config_sha256", "2" * 64),
    ("compilation_config", {"mode": "FULL_AND_PIECEWISE"}),
    ("speculative_tokens", 1), ("max_model_len", 9000),
    ("max_num_seqs", 8), ("tensor_parallel_size", 1), ("fabric", "roce"),
])
def test_scope_mismatches_refuse_in_both_modes(tmp_path, monkeypatch, numerical_owner, graph_card, mode, field, value):
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", mode)
    model, card, record, receipt = graph_card
    # Change the receipt's measured tuple so producer observations stay coherent.
    if field == "fabric":
        receipt["runtime"]["fabric"] = value
    elif field == "image":
        receipt["runtime"]["image"] = value
        for arm in (*receipt["eager_pool"], *receipt["arms"]):
            arm["image"] = value
    elif field == "model_config_sha256":
        receipt["model"]["config_sha256"] = value
    elif field == "compilation_config":
        receipt["arms"][0]["compilation_config"] = value
    else:
        for arm in (*receipt["eager_pool"], *receipt["arms"]):
            arm[field] = value
        if field == "tensor_parallel_size":
            receipt["arms"][0]["graph"]["processes"] = receipt["arms"][0]["graph"]["processes"][:value]
    numerical_owner.finish(receipt)
    if field != "tensor_parallel_size":
        assert receipt["verdict"] == "equal"
    _replace_case_receipt(tmp_path, record, receipt)
    problems = verify(card, model_dir=model, required=["native_export.graph"])
    assert any(field in problem for problem in problems), problems


@pytest.mark.parametrize("damage", [
    "missing_eager_scope", "differing_eager_max_model_len", "differing_arm_image", "differing_arm_src_sha256",
])
def test_shared_rule_refuses_inconsistent_arm_shared_scope_or_header(tmp_path, graph_card, damage):
    model, card, record, receipt = graph_card
    if damage == "missing_eager_scope":
        del receipt["eager_pool"][0]["max_model_len"]
    elif damage == "differing_eager_max_model_len":
        receipt["eager_pool"][0]["max_model_len"] += 128
    elif damage == "differing_arm_image":
        receipt["arms"][0]["image"] = "registry/other@sha256:" + "9" * 64
    elif damage == "differing_arm_src_sha256":
        receipt["arms"][0]["src_sha256"] = "9" * 64
    _replace_case_receipt(tmp_path, record, receipt)
    problems = verify(card, model_dir=model, required=["native_export.graph"])
    assert len(problems) == 1 and "shared scope" in problems[0], problems


@pytest.mark.parametrize("mode,refused", [("0", True), ("1", False)])
def test_only_source_provenance_uses_seal_policy(monkeypatch, capsys, graph_card, mode, refused):
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", mode)
    model, card, record, _ = graph_card
    record["metrics"]["serve_scope"]["tessera_src_sha256"] = "4" * 64
    problems = verify(card, model_dir=model, required=["native_export.graph"])
    assert bool(problems) is refused, problems
    if not refused:
        assert "[DEV-MODE]" in capsys.readouterr().out
    assert record["metrics"]["serve_scope"]["tessera_src_sha256"] == "4" * 64


@pytest.mark.parametrize("damage", [
    "v1", "forged_equal", "incomplete_population", "missing_capture",
    "missing_replay", "missing_class_replay",
])
def test_shared_rule_rederives_numerical_and_replay_refusals(tmp_path, numerical_owner, graph_card, damage):
    model, card, record, receipt = graph_card
    arm = receipt["arms"][0]
    if damage == "v1":
        receipt["schema"] = numerical_owner.SCHEMA_V1
    elif damage == "forged_equal":
        arm["passes"][1]["members"] -= 1
    elif damage == "incomplete_population":
        arm["passes"].pop()
    elif damage == "missing_capture":
        arm["graph"]["processes"][0]["owner_evidence"]["runner@deadbeef"]["captured"] = []
    elif damage == "missing_replay":
        arm["graph"]["processes"][0]["owner_evidence"]["runner@deadbeef"]["replays"] = []
    elif damage == "missing_class_replay":
        arm["graph"]["processes"][0]["owner_evidence"]["runner@deadbeef"]["replays"].pop()
    receipt["verdict"] = "equal"
    _replace_case_receipt(tmp_path, record, receipt)
    problems = verify(card, model_dir=model, required=["native_export.graph"])
    assert any("graph" in problem and ("schema" in problem or "refused" in problem)
               for problem in problems), problems
