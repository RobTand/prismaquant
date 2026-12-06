"""The producer uses kernel build and module kind for cell scope."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from prismaquant import lane_eligibility as lane


def test_matching_kernel_build_does_not_require_the_old_image():
    cell = SimpleNamespace(platform="sm_121", structure="dense", residency_modes=("resident",),
        execution_modes=("eager",), runtime_image="example/old@sha256:" + "a" * 64,
        runtime_kernel_build="build-a")
    context = lane.ServingContext(platform="sm_121", structure="dense", residency="resident",
        runtime_image="example/new@sha256:" + "b" * 64, execution_mode="eager", kernel_build="build-a")
    assert lane.cell_matches_serving_context(cell, context, serving_source_sha256=None)
    cell.runtime_kernel_build = "build-b"
    assert not lane.cell_matches_serving_context(cell, context, serving_source_sha256=None)
    cell.runtime_kernel_build = "build-a"
    cell.structure = "routed_moe"
    assert not lane.cell_matches_serving_context(cell, context, serving_source_sha256=None)


def test_legacy_context_uses_the_compatibility_map():
    context = lane.ServingContext(platform="sm_121", structure="dense", residency="resident",
        runtime_image="example/old@sha256:" + "a" * 64, execution_mode="eager")
    cell = SimpleNamespace(platform="sm_121", structure="dense", residency_modes=("resident",),
        execution_modes=("eager",), runtime_image=context.runtime_image, runtime_kernel_build="build-a")
    assert lane.cell_matches_serving_context(cell, context, serving_source_sha256=None)


def test_cell_parser_preserves_build_and_compatibility_key():
    payload = {"id": "old_cell", "platform": "sm_121", "family": "TESSERA_E4M3_K1",
        "structure": "dense", "regime": "decode", "rungs_q256": [1024],
        "route_status": "backed_with_serve_flag", "qualification": "device_qualified",
        "requires_serve_flags": ["TESSERA_SERVE_MODE=resident"], "predicates": [],
        "requires_plugin": "tessera", "activation_contract": "fp8_per_token_dynamic",
        "executes": [{"symbol": "native.kernel", "decoder": "native_decoder"}],
        "runtime": {"image": "example/old@sha256:" + "a" * 64,
                    "execution_modes": ["eager"], "kernel_build": "build-a"}}
    cell = lane.EligibilityCell.from_dict(payload, "cell", trellis_families=frozenset({"TESSERA_E4M3_K1"}),
        schema=lane.LANE_ELIGIBILITY_SCHEMA_TESSERA_V5, residency_modes=("resident", "streamed"))
    assert cell.runtime_kernel_build == "build-a"
    assert cell.as_dict()["runtime"]["kernel_build"] == "build-a"
    assert lane.cell_key_compatibility([cell])["old_cell"][:2] == ("build-a", "dense")


def test_development_projection_and_review_answer_keep_the_build_name():
    import json
    from prismaquant import tessera_runtime_contract as runtime
    payload = json.loads(runtime.contract_path().read_text())
    payload["lane_eligibility"]["cells"][0]["runtime"]["kernel_build"] = "build-a"
    parsed = runtime._parse(payload, commit="fixture", sha="fixture", path="fixture")
    assert parsed.cells[0].runtime_kernel_build == "build-a"
    answer = runtime.contract_answer(parsed)
    assert any(isinstance(value, dict) and value.get("kernel_build") == "build-a"
               for row in answer["cells"] for value in row)


def test_legacy_compatibility_key_is_not_a_published_kernel_build():
    cell = SimpleNamespace(id="historical_cell", platform="sm_121", structure="dense",
        residency_modes=("resident",), execution_modes=("eager",),
        runtime_image="example/old@sha256:" + "a" * 64, runtime_kernel_build="",
        family="TESSERA_E4M3_K1", regime="decode")
    key = lane.cell_key_compatibility([cell])[cell.id]
    context = lane.ServingContext(platform=cell.platform, structure=cell.structure,
        residency="resident", runtime_image=cell.runtime_image, execution_mode="eager", kernel_build=key[0])
    assert not lane.cell_matches_serving_context(cell, context, serving_source_sha256=None)
    assert lane.cell_matches_serving_context(cell, replace(context, kernel_build=None), serving_source_sha256=None)


def test_image_only_scope_cannot_overlap_across_build_names():
    import copy
    import json
    import pytest
    from prismaquant.digests import canonical_json_sha256
    from prismaquant import tessera_runtime_contract as runtime
    payload = json.loads(runtime.contract_path().read_text())
    cell = payload["lane_eligibility"]["cells"][0]
    cell["runtime"]["kernel_build"] = "build-a"
    variant = copy.deepcopy(cell)
    scope = {"image": variant["runtime"]["image"],
             "execution_modes": sorted(variant["runtime"]["execution_modes"])}
    suffix = canonical_json_sha256(scope, where="fixture")
    variant["id"] = f"{cell['id']}_runtime_{suffix}"
    variant["runtime"]["kernel_build"] = "build-b"
    payload["lane_eligibility"]["cells"].append(variant)
    with pytest.raises(runtime.TesseraContractError, match="overlapping serving scopes"):
        runtime._parse(payload, commit="fixture", sha="fixture", path="fixture")


def test_version_three_table_refuses_a_kernel_only_query():
    _assert_legacy_table_refuses_kernel("tessera.lane-eligibility.v3")


def test_version_four_table_refuses_a_kernel_only_query():
    _assert_legacy_table_refuses_kernel("tessera.lane-eligibility.v4")


def _assert_legacy_table_refuses_kernel(schema):
    from test_lane_eligibility_v4 import _contract, _facts, _parse
    block, formats = _contract()
    block["schema"] = schema
    table = _parse(block, formats)
    ordinary = lane.resolve_unit_route(_facts(), table, platform="sm_121", residency="resident",
        serving_source_sha256=None)
    assert ordinary.route_status == lane.ROUTE_STATUS_BACKED_WITH_SERVE_FLAG
    requested = lane.resolve_unit_route(_facts(), table, platform="sm_121", residency="resident",
        kernel_build="unpublished-build", serving_source_sha256=None)
    assert requested.route_status == lane.ROUTE_STATUS_UNATTESTED
    assert "no per-cell runtime scope" in requested.unattested_reason
    assert requested.regimes == ()


@pytest.mark.parametrize("repo,valid", [
    ("registry.example:1/a", True),
    ("192.168.1.107:5000/a__b/c-d.e", True),
    ("registry.example:65535/a", True),
    ("vllm/vllm-openai", True),
    ("registry.example:0/a", False),
    ("registry.example:080/a", False),
    ("registry.example:65536/a", False),
    ("registry.example:50a0/a", False),
    ("registry.example:5000", False),
    ("registry.example:5000/a:latest", False),
    ("a/../b", False),
    ("a//b", False),
    ("Example/a", False),
])
def test_digest_image_registry_port_and_repository_grammar(repo, valid):
    image = repo + "@sha256:" + "a" * 64
    assert (lane._DIGEST_IMAGE.fullmatch(image) is not None) is valid


@pytest.mark.parametrize("schema", ["tessera.lane-eligibility.v3", "tessera.lane-eligibility.v4"])
@pytest.mark.parametrize("policy", [{"exact_image_only": False}, {"must_understand": []}])
def test_unscoped_schema_refuses_runtime_image_policy(schema, policy):
    from test_lane_eligibility_v4 import _contract, _parse

    block, formats = _contract()
    block["schema"] = schema
    block["cells"][0]["runtime"] = policy
    with pytest.raises(lane.LaneEligibilityError, match="requires a scoped lane schema"):
        _parse(block, formats)
