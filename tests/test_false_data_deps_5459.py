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


@pytest.mark.parametrize("target,owner,dependencies", [
    (
        "test_quality_prefill_acquisition",
        "prismaquant/quality_prefill_population",
        {":prismaquant/digests", ":prismaquant/cost_stage_checkpoint"},
    ),
    (
        "test_pact_tier2",
        "prismaquant/pact_frontier_acquisition",
        {
            ":prismaquant/activation_operators",
            ":prismaquant/pact_campaign_io",
            ":prismaquant/pact_campaign_roles",
            ":prismaquant/pact_continuous_surface",
        },
    ),
])
def test_acquisition_data(targets, target, owner, dependencies):
    rule = targets[target]
    unrelated = {"//:prismaquant/allocator", "//:prismaquant/export_native_compressed",
                 "//:files/prismaquant/serving_profile_specs"}
    assert not data_labels(rule) & unrelated
    assert f"//:{owner}" in targets[rule["library"][1:]]["deps"]
    assert dependencies <= set(rules(ROOT / "BUILD.bazel")[owner]["deps"])


def test_glm_data(targets):
    unrelated = {"//:experiments/adaptive_query_benchmark", "//:experiments/chrome_trace_summary"}
    assert not data_labels(targets["test_glm_tr3_full_vocab"]) & unrelated
