"""Check which files the acquisition and GLM tests get from Bazel."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def rules(path):
    result = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Expr) and node.value.func.id in {"pq_py_library", "pq_py_test"}:
            rule = {arg.arg: ast.literal_eval(arg.value) for arg in node.value.keywords}
            result[rule["name"]] = rule
    return result


@pytest.fixture(scope="module")
def targets():
    return rules(ROOT / "tests" / "BUILD.bazel")


def data_labels(rule):
    return {label.removesuffix(".py") for label in rule.get("data", [])}


@pytest.mark.parametrize("target", [
    "test_campaign_acquisition_intake",
    "test_campaign_acquisition_control_inputs",
    "test_campaign_acquisition_d32",
])
def test_acquisition_data(targets, target):
    rule = targets[target]
    unrelated = {"//:prismaquant/allocator", "//:prismaquant/export_native_compressed",
                 "//:files/prismaquant/serving_profile_specs"}
    assert not data_labels(rule) & unrelated
    assert "//:prismaquant/tessera_acquisition_inputs" in targets[rule["library"][1:]]["deps"]
    owner = rules(ROOT / "BUILD.bazel")["prismaquant/tessera_acquisition_inputs"]
    assert {":prismaquant/digests", ":prismaquant/file_identity", ":prismaquant/contract_checks"} <= set(owner["deps"])


def test_glm_data(targets):
    unrelated = {"//:experiments/adaptive_query_benchmark", "//:experiments/chrome_trace_summary"}
    assert not data_labels(targets["test_glm_tr3_full_vocab"]) & unrelated
