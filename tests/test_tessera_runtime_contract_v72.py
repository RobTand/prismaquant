import json
from copy import deepcopy
from dataclasses import replace

import pytest

from prismaquant import lane_eligibility as lane
from prismaquant import tessera_runtime_contract as runtime
from tessera_runtime_contract_v72_fixtures import (
    BUILDS,
    FAMILY,
    FIXTURE,
    FP8,
    FP8_DEFAULT,
    IMAGE,
    NVFP4,
    PLATFORM,
    STATIC,
    TESSERA_REF,
)


@pytest.fixture
def payload():
    return json.loads(FIXTURE.read_bytes())


def _contract(payload):
    return runtime._parse(payload, commit=TESSERA_REF, sha="fixture", path=str(FIXTURE))


def _lanes(payload):
    return lane.eligibility_table_from_contract(
        payload, version="", commit=TESSERA_REF, sha256="fixture", path=str(FIXTURE))


@pytest.mark.parametrize("policy", [
    {"exact_image_only": True},
    {"exact_image_only": True, "must_understand": []},
    {"exact_image_only": True, "must_understand": "exact_image_only"},
    {"exact_image_only": True, "must_understand": ["exact_image_only", 1]},
    {"exact_image_only": True, "must_understand": ["exact_image_only", ""]},
    {"exact_image_only": True, "must_understand": ["exact_image_only", "exact_image_only"]},
    {"exact_image_only": True, "must_understand": ["image"]},
    {"exact_image_only": True, "must_understand": ["exact_image_only", "future_policy"]},
    {"must_understand": ["exact_image_only"]},
    {"must_understand": ["unknown"]},
    {"exact_image_only": "true", "must_understand": ["exact_image_only"]},
])
def test_runtime_image_policy_refuses_invalid_fields(payload, policy):
    payload["lane_eligibility"]["cells"][0]["runtime"].update(policy)
    with pytest.raises(lane.LaneEligibilityError, match="must.understand|must be a boolean"):
        _lanes(payload)


@pytest.mark.parametrize(("exact", "fields"), [
    (False, ["exact_image_only"]), (True, ["exact_image_only"]),
    (False, ["image"]), (True, ["image", "exact_image_only"]),
])
def test_runtime_image_policy_round_trips(payload, exact, fields):
    row = payload["lane_eligibility"]["cells"][0]
    policy = {"exact_image_only": exact, "must_understand": fields}
    row["runtime"].update(policy)
    cell = _lanes(payload).cells[0]
    for key, value in policy.items():
        assert cell.as_dict()["runtime"][key] == value
    row["runtime"].update(cell.as_dict()["runtime"])
    assert _lanes(payload).cells[0] == cell
    answer = runtime.contract_answer(_contract(payload))["cells"]
    projection = next(item for item in answer if item[0] == cell.id)
    scope = next(value for value in projection if isinstance(value, dict) and "image" in value)
    assert {key: scope[key] for key in policy} == policy


def test_runtime_scope_refuses_invalid_kernel_build(payload):
    scope = payload["lane_eligibility"]["cells"][0]["runtime"]
    with pytest.raises(lane.LaneEligibilityError, match="kernel_build"):
        lane.parse_runtime_scope(scope | {"kernel_build": 42}, "runtime")


@pytest.mark.parametrize("first_exact,second_exact", [(True, True), (True, False), (False, True)])
def test_exact_cell_overlap_uses_image_and_build(payload, first_exact, second_exact):
    from prismaquant.digests import canonical_json_sha256

    first = payload["lane_eligibility"]["cells"][0]
    second = deepcopy(first)
    new_image = "registry.example:5000/serving/runtime@sha256:" + "a" * 64
    second["runtime"]["image"] = new_image
    scope = {"image": new_image, "execution_modes": second["runtime"]["execution_modes"]}
    second["id"] = first["id"].split("_runtime_")[0] + "_runtime_" + canonical_json_sha256(
        scope, where="fixture")
    for row, exact in ((first, first_exact), (second, second_exact)):
        row["runtime"]["kernel_build"] = "shared-build"
        if exact:
            row["runtime"].update(exact_image_only=True, must_understand=["exact_image_only"])
    payload["lane_eligibility"]["cells"] = [first, second]
    if first_exact and second_exact:
        cells = _lanes(payload).cells
        assert lane.cell_kernel_key(cells[0]) != lane.cell_kernel_key(cells[1])
    else:
        with pytest.raises(lane.LaneEligibilityError, match="overlapping serving scopes"):
            _lanes(payload)


def _receipt(payload, name):
    return payload["activation_quantizers"]["platforms"][PLATFORM][1]["contracts"][name]["vectors"]


def _verify(payload, name, **scope):
    return runtime.require_activation_quantizer_attested(
        name, platform=PLATFORM, table=runtime._parse_activation_quantizers(payload, str(FIXTURE)),
        contract_sha256="fixture", **({"executing_image": IMAGE, "kernel_build": BUILDS[name]} | scope))


def test_reads_published_v72_cells_and_operator_registry(payload):
    table = lane.load_eligibility_table(contract_path=FIXTURE)
    contract = _contract(payload)
    assert table.platforms == ("sm_121", "gfx1151", "gfx1201")
    assert [cell.id for cell in table.cells] == [row["id"] for row in payload["lane_eligibility"]["cells"]]
    assert len(contract.cells) == 18
    assert {c.activation_contract for c in contract.cells} == {STATIC, FP8_DEFAULT, "bf16_unquantized"}
    assert contract.supported_quant_methods == ("tessera", "tessera_activation_v1")
    assert contract.stock_activation_overrides == ()
    assert contract.activation_operators[STATIC]["requires_input_global_scale"] is True
    assert contract.activation_operators[FP8]["num_terms"] == 2
    assert contract.activation_operators[FP8_DEFAULT]["scale_scope"] == "per_row_rank_local_k"


def test_bf16_cells_keep_the_identity_activation(payload):
    contract = _contract(payload)
    table = _lanes(payload)
    family = "TESSERA_BF16_K1"
    passthrough = "bf16_unquantized"
    assert passthrough not in contract.activation_operators
    assert table.platform_executes(family, "gfx1151") == passthrough
    cells = [cell for cell in contract.cells if cell.family == family]
    assert {(cell.structure, cell.regime) for cell in cells} == {
        ("dense", "decode"), ("dense", "batch"),
        ("routed_moe", "decode"), ("routed_moe", "batch"),
    }
    assert all(cell.activation_contract == passthrough for cell in cells)


@pytest.mark.parametrize("name, count", [(NVFP4, 8), (FP8, 9)])
def test_v3_matches_published_row_terms(payload, name, count):
    stamp = _verify(payload, name, executing_image="mirror@" + IMAGE.split("@", 1)[1])
    assert stamp["activation_contract"] == name
    assert stamp["generated"]["image"] == IMAGE
    assert stamp["kernel_build"] == BUILDS[name]
    assert stamp["backend"] == "cuda"
    assert stamp["vectors"] == count


@pytest.mark.parametrize("platform", ["gfx1151", "gfx1201"])
def test_v3_selects_the_same_operator_on_each_backend(payload, platform):
    block = payload["activation_quantizers"]
    record = deepcopy(block["platforms"][PLATFORM][1])
    record["contracts"].pop(NVFP4)
    del record["generated"]["compute_capability"]
    record["generated"]["gcn_arch"] = platform
    for vector in record["contracts"][FP8]["vectors"]:
        vector["backend"] = "rocm"
        vector["op"] = ROCM_FP8_OP
        vector["kernel_build"] = "sha256:" + "f" * 64
    block["platforms"][platform] = [record]
    table = _contract(payload).activation_quantizers
    stamp = runtime.require_activation_quantizer_attested(
        FP8, platform=platform, executing_image=IMAGE, kernel_build="sha256:" + "f" * 64, table=table)
    assert stamp["backend"] == "rocm"
    assert stamp["platform"] == platform
    assert stamp["op"] == ROCM_FP8_OP
    assert stamp["generated"]["gcn_arch"] == platform
    assert _verify(payload, FP8)["backend"] == "cuda"
    duplicate = deepcopy(record)
    duplicate["generated"]["image"] = "other@sha256:" + "d" * 64
    block["platforms"][platform].append(duplicate)
    with pytest.raises(runtime.TesseraContractError, match="duplicate row-term attestation"):
        _contract(payload)
    block["platforms"][platform].pop()
    for vector in record["contracts"][FP8]["vectors"]:
        vector["op"] = "example.hip.quantize_e4m3_t2"
    with pytest.raises(runtime.TesseraContractError, match="invalid row_terms_v1 op"):
        _contract(payload)


def test_v3_accepts_legacy_static_probes(payload):
    static, _ = payload["activation_quantizers"]["platforms"][PLATFORM]
    stamp = runtime.require_activation_quantizer_attested(
        STATIC, platform=PLATFORM, executing_image=static["generated"]["image"],
        table=_contract(payload).activation_quantizers)
    assert stamp["op"] == "torch.ops._C.scaled_fp4_quant"
    assert stamp["elements"] == 176


def test_v3_rejects_static_probes_on_a_platform_without_static_cells(payload):
    entries = payload["activation_quantizers"]["platforms"]
    record = deepcopy(entries[PLATFORM][0])
    del record["generated"]["compute_capability"]
    record["generated"]["gcn_arch"] = "gfx1151"
    entries["gfx1151"] = [record]
    with pytest.raises(runtime.TesseraContractError, match="gfx1151.*no cell.*executes"):
        _contract(payload)


@pytest.mark.parametrize("scope", [{}, {"kernel_build": ""}])
def test_row_terms_requires_the_executing_kernel_build(payload, scope):
    with pytest.raises(runtime.TesseraContractError, match="requires.*kernel_build"):
        runtime.require_activation_quantizer_attested(
            FP8, platform=PLATFORM, executing_image=IMAGE,
            table=_contract(payload).activation_quantizers, **scope)


def test_row_term_receipt_has_no_unchecked_verification_method(payload):
    row = _contract(payload).activation_quantizers[PLATFORM][runtime.activation_image_key(IMAGE)][FP8]
    assert row.kernel_build == BUILDS[FP8]
    assert not hasattr(row, "verify")
    assert _verify(payload, FP8)["kernel_build"] == BUILDS[FP8]


def test_v2_refuses_static_probes_under_a_two_term_label(payload):
    block = payload["activation_quantizers"]
    block["schema"] = "tessera.activation-quantizer.v2"
    entries = block["platforms"][PLATFORM]
    entries.pop()
    contracts = entries[0]["contracts"]
    contracts[NVFP4] = contracts.pop(STATIC)
    with pytest.raises(runtime.TesseraContractError, match="requires tessera.activation-quantizer.v3"):
        runtime._parse_activation_quantizers(payload, str(FIXTURE))


@pytest.mark.parametrize("name", [NVFP4, FP8])
@pytest.mark.parametrize("label, term, field", [
    ("Z", 0, "codes_hex"), ("S", 1, "codes_hex"), ("S", 0, "row_scale_f32_bits"),
    ("A", 1, "codes_hex"), ("A-", 0, "codes_hex"), ("A+", 0, "row_scale_f32_bits"),
    ("L", 1, "row_scale_f32_bits"), ("padded", 0, "codes_hex"),
])
def test_v3_refuses_wrong_term_bytes(payload, name, label, term, field):
    vector = next(v for v in _receipt(payload, name) if v["id"] == label)
    output = vector["terms"][term]
    if field == "row_scale_f32_bits":
        bits = output[field][0]
        output[field][0] = f"{int(bits, 16) ^ 1:08x}"
    else:
        bits = output[field]
        output[field] = f"{int(bits[0], 16) ^ 1:x}" + bits[1:]
    with pytest.raises(runtime.TesseraContractError, match="differs from the CPU reference"):
        _verify(payload, name)


def test_v3_refuses_wrong_nvfp4_group_scale(payload):
    output = _receipt(payload, NVFP4)[2]["terms"][0]
    bits = output["group_scales_hex"]
    output["group_scales_hex"] = f"{int(bits[:2], 16) ^ 1:02x}" + bits[2:]
    with pytest.raises(runtime.TesseraContractError, match="group_scales"):
        _verify(payload, NVFP4)


@pytest.mark.parametrize("field, value, match", [
    ("shape", [True, 64], "shape"),
    ("active_mask", [1], "active_mask"),
    ("input_bf16_bits", ["0000"] * 64, "input_bf16_bits"),
    ("op", "tessera.another_quantizer", "op"),
    ("backend", "hip", "backend"),
    ("kernel_build", "sha256:" + "a" * 64, "one op and kernel_build"),
    ("kernel_build", "a" * 64, "must identify"),
])
def test_v3_refuses_invalid_probe_input_or_identity(payload, field, value, match):
    _receipt(payload, FP8)[0][field] = value
    with pytest.raises(runtime.TesseraContractError, match=match):
        _verify(payload, FP8)


def test_v3_refuses_missing_unfloored_boundary(payload):
    vectors = _receipt(payload, FP8)
    vectors[:] = [vector for vector in vectors if vector["id"] != "F"]
    with pytest.raises(runtime.TesseraContractError, match="cover the frozen placements"):
        _verify(payload, FP8)


def test_attestation_requires_an_image_match_and_agrees_with_requested_build(payload):
    with pytest.raises(runtime.TesseraContractError, match="does not match kernel_build"):
        _verify(payload, FP8, kernel_build=BUILDS[NVFP4])
    with pytest.raises(runtime.TesseraContractError, match="none|named none"):
        _verify(payload, FP8, executing_image="")
    with pytest.raises(runtime.TesseraContractError, match="no quantiser attestation"):
        _verify(payload, FP8, executing_image="other@sha256:" + "f" * 64)
    entries = payload["activation_quantizers"]["platforms"][PLATFORM]
    entries.append(deepcopy(entries[1]))
    entries[2]["generated"]["image"] = "mirror@" + IMAGE.split("@", 1)[1]
    with pytest.raises(runtime.TesseraContractError, match="second attestation"):
        _verify(payload, FP8)


@pytest.mark.parametrize("field,value", [("num_terms", True), ("group_size", 16.0),
                                         ("requires_input_global_scale", 1)])
def test_operator_registry_refuses_noncanonical_types(payload, field, value):
    payload["activation_operators"][STATIC][field] = value
    with pytest.raises(runtime.TesseraContractError, match="frozen operator registry"):
        _contract(payload)


def test_stock_override_names_the_stock_quant_method_and_runtime(payload):
    override = {
        "activation_operator": NVFP4, "stock_quant_method": "compressed-tensors",
        "overrides": {"method": "vllm.example.apply"}, "loaded_by": "tessera.serving.example",
        "qualified_runtime": {"platform": PLATFORM},
        "evidence": [],
    }
    payload["stock_activation_overrides"].append(override)
    assert _contract(payload).stock_activation_overrides == (override,)
    override["qualified_runtime"] = {}
    with pytest.raises(runtime.TesseraContractError, match="qualified_runtime"):
        _contract(payload)
    override["qualified_runtime"] = {"platform": PLATFORM}
    override["stock_quant_method"] = " "
    with pytest.raises(runtime.TesseraContractError, match="stock_quant_method"):
        _contract(payload)
    override["stock_quant_method"] = "compressed-tensors"
    override["required_quant_method"] = "tessera_activation_v1"
    with pytest.raises(runtime.TesseraContractError, match="required_quant_method"):
        _contract(payload)


def test_stock_override_identity_includes_the_library(payload):
    def override(prefix):
        return {
            "activation_operator": NVFP4, "stock_quant_method": "compressed-tensors",
            "overrides": {"method": "vllm.example.apply"}, "loaded_by": "tessera.serving.example",
            "qualified_runtime": {"platform": PLATFORM, "mode": "eager"},
            "evidence": [], "library": {"module_name_prefix": prefix, "filename_glob": prefix + "*.so",
                                        "match": "basename_fnmatch", "source": f"csrc/{prefix}.cu"},
        }

    first, second = override("tessera_example_a"), override("tessera_example_b")
    shared_library = dict(first, qualified_runtime={"platform": PLATFORM, "mode": "compiled"})
    payload["stock_activation_overrides"] = [first, second, shared_library]
    assert _contract(payload).stock_activation_overrides == (first, second, shared_library)
    payload["stock_activation_overrides"].append(dict(
        first, qualified_runtime={"mode": "eager", "platform": PLATFORM},
        overrides={"method": "another.method"}))
    with pytest.raises(runtime.TesseraContractError, match="repeats a stock activation override"):
        _contract(payload)


def _scoped_cells(payload):
    block = payload["lane_eligibility"]
    raw = next(row for row in block["cells"] if row["family"] == FAMILY
               and row["regime"] == "decode" and row["structure"] == "dense"
               and row["runtime"]["image"] == IMAGE)
    raw = deepcopy(raw)
    raw["id"] = "tessera_e4m3_k1_dense_sm121_decode_resident"
    raw["runtime"]["execution_modes"] = ["compiled"]
    for measurement in raw["evidence"]["kl"]:
        measurement["execution_modes"] = ["compiled"]
    t2 = deepcopy(raw)
    t2["id"] += "_" + FP8
    t2["activation_contract"] = FP8
    t2["executes"] = [{"symbol": "tessera::fused_window_dense_t2",
                       "decoder": "native_fused_window_dense_e4m3_t2"}]
    replay = deepcopy(t2)
    replay["id"] += "_full_replay"
    replay["runtime"]["graph_mode"] = "full_replay"
    block["cells"] = [raw, t2, replay]
    block["platforms"][PLATFORM]["activation_contracts"][FAMILY].append(FP8)
    return block["cells"]


def test_lookup_keeps_activation_and_graph_scopes_distinct(payload):
    _scoped_cells(payload)
    table = _lanes(payload)
    legacy, t2, replay = table.cells
    assert len(set(lane.cell_key_compatibility(table.cells).values())) == 3
    assert replay.as_dict()["runtime"]["graph_mode"] == "full_replay"
    assert table.platform_backs(FAMILY, PLATFORM, activation_contract=FP8)
    facts = lane.UnitStructuralFacts(
        "model.linear", FAMILY + "_R1024", FAMILY, None, None, "dense",
        False, 4096, 4096, rate_q256=1024)
    target = dict(platform=PLATFORM, residency="resident", runtime_image=IMAGE,
                  execution_mode="compiled", serving_source_sha256=None)

    def match(**scope):
        return lane.resolve_unit_route(facts, table, **target, **scope).regimes[0].cell_id

    assert match() == legacy.id
    assert match(activation_contract=FP8) == t2.id
    assert match(activation_contract=FP8, graph_mode="cuda_graph") == replay.id
    assert match(activation_contract=FP8, graph_mode="full_replay") == replay.id
    assert match(graph_mode="full_replay") is None
    payload["lane_eligibility"]["cells"] = payload["lane_eligibility"]["cells"][1:]
    table = _lanes(payload)
    assert match() is None


def test_new_cell_id_and_platform_operator_must_agree_with_scope(payload):
    _, t2, _ = _scoped_cells(payload)
    t2["id"] = "wrong"
    with pytest.raises(lane.LaneEligibilityError, match="id must derive"):
        _lanes(payload)
    payload["lane_eligibility"]["platforms"][PLATFORM]["activation_contracts"][FAMILY].pop()
    with pytest.raises(lane.LaneEligibilityError, match="outside the platform"):
        _lanes(payload)


def test_scope_id_and_kernel_key_use_publisher_mode_order(payload):
    legacy, _, _ = _scoped_cells(payload)
    legacy["id"] += "_runtime_b2d7905353cafd254b89d4a663236ddfcc9c6b8e86a6806196564f3de8767aab"
    legacy["runtime"]["execution_modes"] = ["eager", "compiled"]
    canonical = _lanes(payload).cells[0]
    legacy["runtime"]["execution_modes"].reverse()
    reversed_modes = _lanes(payload).cells[0]
    assert reversed_modes.id == canonical.id == legacy["id"]
    assert lane.cell_kernel_key(reversed_modes) == lane.cell_kernel_key(canonical)
    assert reversed_modes.execution_modes == ("eager", "compiled")
    manual = replace(canonical, execution_modes=("compiled", "eager"))
    assert lane.cell_kernel_key(manual) == lane.cell_kernel_key(canonical)


def test_compiled_is_an_execution_mode_and_invalid_as_a_graph_mode(payload):
    _, t2, _ = _scoped_cells(payload)
    t2["runtime"]["graph_mode"] = "compiled"
    with pytest.raises(lane.LaneEligibilityError, match="graph_mode"):
        _lanes(payload)


@pytest.mark.parametrize("platform,capability", [("sm_86", [8, 6]), ("sm_120", [12, 0])])
def test_cuda_platform_ids_match_the_published_operator_axis(payload, platform, capability):
    platforms = payload["lane_eligibility"]["platforms"]
    entry = deepcopy(platforms[PLATFORM])
    entry.update(compute_capability=capability, serve_image=None)
    platforms[platform] = entry
    assert _lanes(payload).platform_backs(FAMILY, platform, activation_contract=FP8_DEFAULT)
    entry["compute_capability"][0] = True
    with pytest.raises(lane.LaneEligibilityError, match="compute_capability"):
        _lanes(payload)


@pytest.mark.parametrize("version", [70, 71])
def test_legacy_contracts_accept_v2_without_activation_axes(payload, version):
    original_ids = [row["id"] for row in payload["lane_eligibility"]["cells"]]
    payload["contract_version"] = version
    for key in ("activation_operators", "supported_quant_methods", "stock_activation_overrides"):
        del payload[key]
    for row in (*payload["formats"], *payload["lane_eligibility"]["platforms"].values()):
        del row["activation_contracts"]
    block = payload["activation_quantizers"]
    block["schema"] = "tessera.activation-quantizer.v2"
    block["platforms"][PLATFORM].pop()
    contract = _contract(payload)
    assert contract.activation_operators == {}
    assert [cell.id for cell in contract.cells] == original_ids
    assert all(cell.graph_mode == "none" for cell in contract.cells)
    table = _lanes(payload)
    family = "TESSERA_E2M1_K2"
    assert table.platform_executes(family, "gfx1151") is None
    assert table.platform_executes(family, "gfx1151", activation_contract=STATIC) is None
    assert table.platform_executes(family, "gfx1151", activation_contract=NVFP4) == "unstated"


@pytest.mark.parametrize("version", [72, 73, 74])
def test_fused_operator_licence_depends_on_contract_version(payload, version):
    payload["contract_version"] = version
    payload["quant_method"]["accepted"] = ["tessera", "tessera_activation_v1"]
    assert _contract({**payload, "contract_version": 72}).supported_quant_methods == (
        "tessera", "tessera_activation_v1")
    fields = payload["fused_module"]["fields"]
    fields.pop("activation_contract", None)
    if version >= 74:
        with pytest.raises(runtime.TesseraContractError, match="activation_contract must be shared"):
            _contract(payload)
    else:
        assert "activation_contract" not in _contract(payload).fused_module.fields
    fields["activation_contract"] = "shared"
    assert _contract(payload).fused_module.fields["activation_contract"] == "shared"
    fields["activation_contract"] = "per_member"
    with pytest.raises(runtime.TesseraContractError, match="activation_contract must be shared"):
        _contract(payload)
    if version == 74:
        payload["quant_method"]["accepted"] = ["tessera"]
        with pytest.raises(runtime.TesseraContractError, match="quant_method disagrees"):
            _contract(payload)


ROCM_FP8_OP = "tessera.rdna_quant.e4m3_per_row_unfloored_t2_packed"


def _bare_metal_fp8(payload, platform):
    table = payload["activation_quantizers"]
    entry = deepcopy(table["platforms"][PLATFORM][1])
    entry["generated"].pop("compute_capability")
    entry["generated"].update(image=None, vllm=None, gcn_arch=platform)
    entry["contracts"].pop(NVFP4)
    for vector in entry["contracts"][FP8]["vectors"]:
        vector.update(backend="rocm", op=ROCM_FP8_OP, kernel_build="sha256:" + "b" * 64)
    table["platforms"][platform] = [entry]
    return entry


@pytest.mark.parametrize("platform", ["gfx1151", "gfx1201"])
def test_bare_metal_rocm_preserves_explicit_null_provenance(payload, platform):
    assert payload["lane_eligibility"]["platforms"][platform]["serve_image"] is None
    _bare_metal_fp8(payload, platform)
    table = _contract(payload).activation_quantizers
    entry, = table[platform].values()
    row = entry[FP8]
    assert row.generated.image is None
    assert row.generated.vllm is None
    assert row.answer()[:5] == [platform, FP8, None, "rocm", ROCM_FP8_OP]
    stamp = runtime.require_activation_quantizer_attested(
        FP8, platform=platform, table=table, executing_image=None, kernel_build=row.kernel_build)
    assert stamp["generated"]["image"] is None
    assert stamp["generated"]["vllm"] is None
    assert stamp["generated"]["gcn_arch"] == platform
    assert stamp["op"] == ROCM_FP8_OP
    assert stamp["vectors"] == 9
    with pytest.raises(runtime.TesseraContractError, match="requires the executing_image"):
        runtime.require_activation_quantizer_attested(
            FP8, platform=platform, table=table, kernel_build=row.kernel_build)
    with pytest.raises(runtime.TesseraContractError, match="does not match kernel_build"):
        runtime.require_activation_quantizer_attested(
            FP8, platform=platform, table=table, executing_image=None, kernel_build=BUILDS[FP8])


@pytest.mark.parametrize("kind", ["container", "cuda", "static", "v2", "wrong_backend", "half_null", "lane_backend", "lane_arch", "missing_lane_arch"])
def test_null_provenance_refuses_outside_bare_metal_rocm(payload, kind):
    block = payload["activation_quantizers"]
    if kind == "cuda":
        block["platforms"][PLATFORM][1]["generated"].update(image=None, vllm=None)
        match = "generated.image"
    else:
        platform = "gfx1151"
        entry = _bare_metal_fp8(payload, platform)
        match = "generated.image"
        if kind == "container":
            payload["lane_eligibility"]["platforms"][platform]["serve_image"] = IMAGE
        elif kind in ("lane_backend", "lane_arch", "missing_lane_arch"):
            lane = payload["lane_eligibility"]["platforms"][platform]
            if kind == "lane_backend":
                lane["backend"] = "cuda"
            elif kind == "lane_arch":
                lane["gcn_arch"] = "gfx1201"
            else:
                del lane["gcn_arch"]
        elif kind == "static":
            entry["contracts"][STATIC] = deepcopy(block["platforms"][PLATFORM][0]["contracts"][STATIC])
        elif kind == "v2":
            block["schema"] = runtime.ACTIVATION_QUANTIZER_SCHEMA_V2
            block["platforms"][PLATFORM].pop()
            entry["generated"]["compute_capability"] = "11.5"
        elif kind == "wrong_backend":
            entry["contracts"][FP8]["vectors"][0]["backend"] = "cuda"
            match = "invalid row_terms_v1 kind or backend"
        elif kind == "half_null":
            entry["generated"]["vllm"] = "0.30"
    with pytest.raises(runtime.TesseraContractError, match=match):
        runtime._parse_activation_quantizers(payload, str(FIXTURE))
