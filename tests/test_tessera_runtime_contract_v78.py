"""Contract v76-v78 regression checks: Order 6C regdirect, v77 FP16 stamps, v78 arithmetic identities."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json

import pytest
from tessera import e4m3_operands, metadata
from tessera.serving import contract as tessera_contract

from prismaquant import lane_eligibility as lane
from prismaquant import tessera_runtime_contract as runtime
from prismaquant.activation_operators import FP8_T2
from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin, require_pinned_tessera_runtime


QWEN4_V81 = "8bcb14650818f5daccea56b97d8d25193f1d7ecd2d4acbd3b79fb9be39ae5799"
QWEN4_V87 = "a9f987fdbd3e4493973ca4715eeb707620ef7d4fb3c8c391a0a9b7d730fbb70d"
QWEN4_V88 = "bb9a79c4709c1d2aed234b486b17175bac662764ac40e210b53794b63532259d"
QWEN4_V89 = "008bfe7b637722ea22255f2149c19755faee6a14bac58c1e2f9f9d9c1db8e61e"
QWEN4_V91RC = "593d0337c08e3e02af8967725bef192ce3da29e97a4f62eaddb4ce9625d370bc"


def _installed_payload() -> dict:
    return json.loads(runtime.contract_path().read_text(encoding="utf-8"))

def _parse_table(payload: dict) -> lane.EligibilityTable:
    return lane.eligibility_table_from_contract(payload, version="1.89.0", commit="fixture", sha256="fixture", path="fixture")

def _parse_contract(payload: dict) -> runtime.TesseraContract:
    return runtime._parse(payload, commit="fixture", sha="fixture", path="fixture")

def _gfx1201_bf16_cell(payload: dict) -> dict:
    return next(c for c in payload["lane_eligibility"]["cells"] if
                c["id"] == "tessera_bf16_k1_dense_gfx1201_decode_resident")

def _regdirect_payload(payload: dict) -> tuple[dict, dict]:
    cell = deepcopy(next(c for c in payload["lane_eligibility"]["cells"]
                         if c["family"] == "TESSERA_E4M3_K1" and c["structure"] == "routed_moe" and c["regime"] == "decode"))
    cell.update(
        id=f"tessera_e4m3_k1_routed_moe_sm121_decode_resident_{FP8_T2}",
        activation_contract=FP8_T2, rungs_q256=[1024, 1536], run_tables=[[4], [6]],
        executes=[{"symbol": "tessera::routed_regdirect_classes", "decoder": "native_routed_regdirect_e4m3_t2"}],
    )
    payload["lane_eligibility"]["cells"].append(cell)
    return payload, cell


def test_current_pin_retains_arithmetic_identities_and_publishes_rdna_extensions():
    require_pinned_tessera_runtime()
    payload = _installed_payload()
    contract, table, pin = _parse_contract(payload), _parse_table(payload), load_tessera_serving_runtime_pin()
    assert contract.contract_version == 89 and len(contract.cells) == 106 and len(contract.native_extensions) == 12
    assert [lib["name"] for lib in contract.native_libraries] == ["tessera-wire-rs.so"]
    assert {row["architecture"] for row in payload["construction"]["architectures"]} >= {
        "Qwen4MoeForConditionalGeneration", "Qwen4ExpMTP",
    }
    runtime.require_pin_native_extensions_match_contract(contract, pin)
    assert {
        "tessera_regdirect_routed", "tessera_two_term_fp8_quant",
        "tessera_rdna_quant_", "tessera_rdna_regdirect_a4_",
        "tessera_rdna_regdirect_bf16_", "tessera_rdna_regdirect_e4m3_",
    } <= {e.module_name_prefix for e in pin.serving_native_extensions}
    qwen4, = (row for row in payload["construction"]["architectures"]
              if row["architecture"] == "Qwen4MoeForConditionalGeneration")
    assert qwen4["selected_targets"]
    assert table.platform_arithmetic_identities("TESSERA_E2M1_K2", "sm_121") == ("sm_121.mma.mxf4nvf4.v1",)
    assert table.platform_arithmetic_identities("TESSERA_E4M3_K1", "sm_121") == ()
    assert table.platform_arithmetic_identities("TESSERA_BF16_K1", "gfx1151") == ("gfx1151.wmma.ones_complement.v1:bf16",)
    assert table.platform_arithmetic_identities("TESSERA_BF16_K1", "gfx1201") == ("gfx1201.wmma.rne.v1:bf16",)
    assert table.platform_arithmetic_identities("TESSERA_BF16_K1", "sm_90") == ()
    assert table.platform_entries["gfx1201"].answer()["arithmetic_identities"]["TESSERA_BF16_K1"] == ["gfx1201.wmma.rne.v1:bf16"]
    with pytest.raises(KeyError, match="UNKNOWN_FAMILY"):
        table.platform_arithmetic_identities("UNKNOWN_FAMILY", "sm_121")


def test_qwen4_cells_bind_image_and_keep_the_smoke_gate():
    snapshot = runtime.installed_runtime_snapshot()
    pin = snapshot.require_exact_pin()
    assert pin.serving_source_sha256 is None
    cells = [cell for cell in snapshot.eligibility.cells if cell.runtime_exact_image_only]
    codes = {
        QWEN4_V81: (20, "5d683aa93ccb31cc09e1e7908bdee747da97a115",
                 "b2be94c8c10a677d4e87a600f0b220d271a36a8fdb8fca4b5b768b6f45594f41"),
        QWEN4_V87: (12, "16ac8ab3fa37432ceb1ef8036ac04f2f72f33b55",
                 "9bfc839de777f59cb3b0cbfca4e6e28aeabdf7cfdd6e1fa22e0916976c45742a"),
        QWEN4_V88: (16, "980c6d76b3535192a0153ba3d639df8ab67ee441",
                 "914fda95f27f49952c1134b73f889fee2fcc080108dd716838e726d9a7c2c8bf"),
        QWEN4_V89: (16, "46de4f36c438fa23753fc10764795c7d1257b837",
                 "6b04bb7ac7dd7b7dc4fa601badec88954094717f4c78abcd4b628f79f3ba5ef1"),
        QWEN4_V91RC: (8, "83b282dd4abbee2d92c022da5710ad2b4ea6e727",
                   "ac6ff3138cffc839b9d0bb9285869ec139949bd057cf369c8b34f093065f7d36"),
    }
    assert len(cells) == 72
    for digest, (count, _, _) in codes.items():
        assert sum(c.runtime_image.endswith("@sha256:" + digest) for c in cells) == count
    refused = set()
    for cell in cells:
        assert cell.qualification == "device_qualified"
        assert cell.runtime_must_understand == ("exact_image_only",)
        _, commit, source = codes[cell.runtime_image.rpartition("@sha256:")[2]]
        assert (cell.runtime_tessera_commit, cell.runtime_serving_source_sha256) == (commit, source)
        context = lane.ServingContext(
            platform="sm_121", structure=cell.structure, residency="resident",
            runtime_image=cell.runtime_image, execution_mode="eager",
            kernel_build=cell.runtime_kernel_build, activation_contract=cell.activation_contract)
        assert lane.cell_serving_code_admits(cell) == (True, "")
        assert lane.cell_matches_serving_context(cell, context)
        assert lane.cell_matches_serving_context(cell, replace(context, kernel_build=None))
        assert not lane.cell_matches_serving_context(cell, replace(context, kernel_build="wrong-build"))
        foreign = "example/alias@" + cell.runtime_image.split("@")[1]
        assert not lane.cell_matches_serving_context(cell, replace(context, runtime_image=foreign))
        admits, reason = lane.cell_evidence_admits(cell)
        if not admits:
            assert "evidence.smoke.status='repetitive'" in reason
            assert cell.runtime_image.endswith(QWEN4_V81)
            refused.add((cell.activation_contract, cell.structure, cell.regime))
    assert refused == {("fp8_per_token_dynamic", structure, regime)
                       for structure in ("dense", "routed_moe") for regime in ("batch", "decode")}


@pytest.mark.parametrize(("image", "routed_e2m1_min", "has_fp8_t1"), [
    (QWEN4_V81, 128, False), (QWEN4_V87, 256, False), (QWEN4_V88, 128, True), (QWEN4_V89, 128, True),
    (QWEN4_V91RC, None, True),
])
def test_qwen4_measured_rungs_and_mixed_fused_receipt(image, routed_e2m1_min, has_fp8_t1):
    payload = _installed_payload()
    assert _parse_contract(payload).fused_module.mixed_rung_receipt
    cells = [cell for cell in _parse_table(payload).cells if cell.runtime_image.endswith("@sha256:" + image)]
    # The v91 RC image has no E2M1 cell and no routed E4M3 cell (None).
    v91rc = routed_e2m1_min is None
    ladders = {
        ("TESSERA_BF16_K1", "bf16_unquantized"): (range(256, 3585, 128), range(256, 2049, 128)),
        ("TESSERA_E4M3_K1", FP8_T2): (set(range(256, 2049, 128)) | {1088}, None if v91rc else (512, 768, 1024, 1280)),
        ("TESSERA_E2M1_K2", "e2m1_group16_ue4m3_dynamic_t2"): (None, None) if v91rc else (
            range(128, 1025, 64), range(routed_e2m1_min, 1025, 64)),
    }
    if has_fp8_t1:
        ladders[("TESSERA_E4M3_K1", "fp8_per_token_dynamic")] = (
            set(range(256, 2049, 128)) | {1088}, None if v91rc else range(256, 2049, 128)
        )
    for (family, operator), (dense, routed) in ladders.items():
        for structure, rungs in (("dense", dense), ("routed_moe", routed)):
            pair = [c for c in cells if (c.family, c.activation_contract, c.structure) == (family, operator, structure)]
            assert {c.regime for c in pair} == (set() if rungs is None else {"decode", "batch"})
            assert all(set(c.rungs_q256) == set(rungs) for c in pair)


def test_v83_rdna_fp8_t2_checks_the_extension_predicate_and_exact_launch_pair():
    payload = _installed_payload()
    cell = next(c for c in payload["lane_eligibility"]["cells"] if c["platform"] == "gfx1201"
                and c["activation_contract"] == FP8_T2 and c["structure"] == "dense")
    table = _parse_table(payload)
    parsed = next(c for c in table.cells if c.id == cell["id"])
    assert [claim.extension for claim in lane.lane_claims_for_cell(parsed, table.lanes)] == ["tessera_rdna_regdirect_e4m3_"]
    assert lane.cell_rung_launches(parsed, 1024, table.lanes)[2] == (
        ("tessera::rdna_regdirect_dense_e4m3_t2", "native_rdna_regdirect_dense_e4m3_t2"),)
    owner = next(row for row in payload["native_extensions"] if row["module_name_prefix"] == "tessera_rdna_regdirect_e4m3_")
    owner["lane"]["requires"].update(column_rates=[1], column_rates_routed_moe=[1])
    assert not lane.cell_rung_launches(parsed, 1024, _parse_table(payload).lanes)[0]
    cell["executes"][0]["decoder"] = "native_rdna_regdirect_dense_e4m3"
    with pytest.raises(lane.LaneEligibilityError, match="unknown RDNA register-direct launch"):
        _parse_table(payload)


def test_v76_regdirect_t2_in_plugin_launch_admits_and_blocks_bypasses(monkeypatch):
    for reverse_rows in (False, True):
        payload, cell = _regdirect_payload(_installed_payload())
        if reverse_rows:
            payload["native_extensions"] = list(reversed(payload["native_extensions"]))
        table = _parse_table(payload)
        parsed = next(c for c in table.cells if c.id == cell["id"])
        assert [c.extension for c in lane.lane_claims_for_cell(parsed, table.lanes)] == ["tessera_regdirect_routed"]
        admits, why, launches = lane.cell_rung_launches(parsed, 1024, table.lanes)
        assert admits and not why and launches == (("tessera::routed_regdirect_classes", "native_routed_regdirect_e4m3_t2"),)
        admits_hi, why_hi, launches_hi = lane.cell_rung_launches(parsed, 1536, table.lanes)
        assert not admits_hi and not launches_hi and "tessera_regdirect_routed" in why_hi

    for symbol, decoder, match in (
        ("tessera::unexpected_symbol", "native_routed_regdirect_e4m3_t2", "tessera_regdirect_routed"),
        ("tessera::routed_regdirect_classes", "torch_window", "native_routed_regdirect_e4m3_t2"),
    ):
        broken, cell = _regdirect_payload(_installed_payload())
        cell["executes"] = [{"symbol": symbol, "decoder": decoder}]
        with pytest.raises(lane.LaneEligibilityError, match=match):
            _parse_table(broken)

    # Bogus `tessera` extension prefix or missing `tessera_regdirect_routed` owner must still refuse.
    for decoder, drop_owner, match in (
        ("torch_window", False, "native_routed_regdirect_e4m3_t2"),
        ("native_routed_regdirect_e4m3_t2", True, "tessera_regdirect_routed"),
    ):
        broken, cell = _regdirect_payload(_installed_payload())
        cell["executes"] = [{"symbol": "tessera::routed_regdirect_classes", "decoder": decoder}]
        broken["lane_eligibility"]["cells"] = [cell]
        if drop_owner:
            broken["native_extensions"] = [r for r in broken["native_extensions"] if r["module_name_prefix"] != "tessera_regdirect_routed"]
        bogus = deepcopy(broken["native_extensions"][0])
        bogus.update(module_name_prefix="tessera", filename_glob="tessera*.so", lane={"decoder": decoder})
        broken["native_extensions"].append(bogus)
        with pytest.raises(lane.LaneEligibilityError, match=match):
            _parse_table(broken)

    # Removing tessera_regdirect_routed must refuse even if the quantizer helper adds a weaker predicate.
    weak_helper, _ = _regdirect_payload(_installed_payload())
    weak_helper["native_extensions"] = [r for r in weak_helper["native_extensions"] if r["module_name_prefix"] != "tessera_regdirect_routed"]
    helper = next(r for r in weak_helper["native_extensions"] if r["module_name_prefix"] == "tessera_two_term_fp8_quant")
    helper["lane"]["requires"] = {"column_rates": [1, 2, 3, 4, 5, 6, 7, 8], "window_bits": [14], "body": "window", "plane": "channel"}
    with pytest.raises(lane.LaneEligibilityError, match="tessera_regdirect_routed"):
        _parse_table(weak_helper)

    # Regdirect launch outside resident routed TESSERA_E4M3_K1 T=2 scope (dense BF16, routed T=1, streamed T=2) refuses.
    for pick, extra in (
        (lambda c: c["family"] == "TESSERA_BF16_K1" and c["structure"] == "dense", None),
        (lambda c: c["family"] == "TESSERA_E4M3_K1" and c["structure"] == "routed_moe", None),
        (None, ("requires_serve_flags", ["TESSERA_SERVE_MODE=streamed"])),
    ):
        if pick is not None:
            broken = _installed_payload()
            next(c for c in broken["lane_eligibility"]["cells"] if pick(c))["executes"] = [
                {"symbol": "tessera::routed_regdirect_classes", "decoder": "native_routed_regdirect_e4m3_t2"}]
        else:
            broken, target = _regdirect_payload(_installed_payload())
            target.update({extra[0]: extra[1], "id": f"tessera_e4m3_k1_routed_moe_sm121_decode_streamed_{FP8_T2}"})
        with pytest.raises(lane.LaneEligibilityError, match="outside its resident routed"):
            _parse_table(broken)

    # Historical v76/early-v77 producer publishing the pair without REGDIRECT_T2_PLATFORM must fail closed.
    from tessera import regdirect_launch
    with monkeypatch.context() as mp:
        mp.delattr(regdirect_launch, "REGDIRECT_T2_PLATFORM")
        with pytest.raises(lane.LaneEligibilityError, match="REGDIRECT_T2_PLATFORM"):
            _parse_table(_regdirect_payload(_installed_payload())[0])


@pytest.mark.parametrize("mutation, match", [
    (lambda p: p["sm_121"].__setitem__("compute_capability", [12, 0]), "names platform 'sm_120'"),
    (lambda p: p["gfx1151"].__setitem__("gcn_arch", "gfx1201"), "names platform 'gfx1201'"),
    (lambda p: p["gfx1201"]["arithmetic_identities"].pop("TESSERA_BF16_K1"), "must name every format family"),
    (lambda p: p["gfx1151"]["arithmetic_identities"].__setitem__("TESSERA_BF16_K1", ["gfx1201.wmma.rne.v1:bf16"]), "distinct arithmetic identities"),
    (lambda p: p["gfx1201"]["arithmetic_identities"].__setitem__("TESSERA_BF16_K1", ["gfx1201.wmma.rne.v1:bf16"] * 2), "distinct arithmetic identities"),
    (lambda p: p["gfx1151"]["arithmetic_identities"].__setitem__("TESSERA_E4M3_K1", ["gfx1151.wmma.ones_complement.v1:f16"]), "unbacked family"),
])
def test_v78_platform_arithmetic_identities_and_arch_key_refusals(mutation, match):
    payload = _installed_payload()
    mutation(payload["lane_eligibility"]["platforms"])
    with pytest.raises(lane.LaneEligibilityError, match=match):
        _parse_table(payload)

def test_pre_v72_platform_axis_still_enforces_arch_key_consistency():
    payload = _installed_payload()
    payload["contract_version"] = 60
    payload["lane_eligibility"]["schema"] = lane.LANE_ELIGIBILITY_SCHEMA_TESSERA_V11
    for entry in payload["lane_eligibility"]["platforms"].values():
        entry.pop("activation_contracts", None); entry.pop("arithmetic_identities", None)
    for row in payload["formats"]:
        row.pop("activation_contracts", None)
    for cell in payload["lane_eligibility"]["cells"]:
        for launch in cell["executes"]:
            launch.pop("rungs_q256", None)
    payload["lane_eligibility"]["platforms"]["sm_121"]["compute_capability"] = [8, 6]
    with pytest.raises(lane.LaneEligibilityError, match="names platform 'sm_86'"):
        _parse_table(payload)

def test_v78_producer_valid_sm121_arithmetic_drift_null_and_space_receipt():
    base_payload = _installed_payload()
    cell = next(c for c in base_payload["lane_eligibility"]["cells"] if c["family"] == "TESSERA_E2M1_K2")
    cell["arithmetic_identity"] = "sm_121.mma.mxf4nvf4.v1"
    cell["evidence"]["arithmetic"] = {
        "receipt": "docs/measurements/numerics/sample report.json", "sha256": "1" * 64, "scope": lane.ARITHMETIC_SCOPE,
        "silicon_receipt": {"schema": "tessera.fp4_mma_attestation.v1", "arithmetic_identity": "sm_121.mma.mxf4nvf4.v1",
                            "receipt": "docs/measurements/numerics/sm121 live.json", "sha256": "2" * 64},
    }
    tessera_contract.validate_serving_contract(base_payload)
    before = runtime.contract_answer(_parse_contract(base_payload))
    for mutate in (
        lambda c: c["evidence"]["arithmetic"].__setitem__("sha256", "3" * 64),
        lambda c: c["evidence"]["arithmetic"]["silicon_receipt"].__setitem__("sha256", "4" * 64),
        lambda c: c.__setitem__("arithmetic_identity", None),
    ):
        moved = deepcopy(base_payload)
        mutate(next(c for c in moved["lane_eligibility"]["cells"] if c["id"] == cell["id"]))
        tessera_contract.validate_serving_contract(moved)
        assert any(cell["id"] in line for line in runtime._answer_drift(before, runtime.contract_answer(_parse_contract(moved))))

def test_v78_non_sm121_cell_requires_arithmetic_identity_and_silicon_receipt():
    payload = _installed_payload()
    cell = _gfx1201_bf16_cell(payload)
    parsed = next(c for c in _parse_table(payload).cells if c.id == cell["id"])
    assert parsed.arithmetic_identity == "gfx1201.wmma.rne.v1:bf16" and parsed.as_dict()["arithmetic_identity"] == "gfx1201.wmma.rne.v1:bf16"
    assert parsed.evidence.arithmetic is not None and parsed.evidence.arithmetic.silicon_receipt.schema == "tessera.rdna-wmma-arith-receipt.v1"
    for mutate, match in (
        (lambda c, _p: c.pop("arithmetic_identity"), "arithmetic_identity is required"),
        (lambda c, _p: c.__setitem__("arithmetic_identity", None), "arithmetic_identity is required"),
        (lambda c, _p: c["evidence"]["arithmetic"].pop("silicon_receipt"), "silicon_receipt is required"),
        (lambda c, _p: c["evidence"].pop("arithmetic"), "silicon_receipt is required"),
        (lambda c, _p: c["evidence"]["arithmetic"]["silicon_receipt"].__setitem__("schema", "tessera.fp4_mma_attestation.v1"), "schema must be"),
        (lambda c, _p: c["evidence"]["arithmetic"]["silicon_receipt"].__setitem__("receipt", "docs/measurements/other.md"), "numerics JSON receipt"),
        (lambda c, _p: c["evidence"]["arithmetic"].__setitem__("scope", "unscoped"), "scope must be"),
        (lambda _c, p: p["lane_eligibility"]["platforms"]["gfx1201"]["arithmetic_identities"].__setitem__("TESSERA_BF16_K1", []), "not declared in platforms"),
    ):
        broken = _installed_payload()
        mutated = _gfx1201_bf16_cell(broken)
        mutate(mutated, broken)
        with pytest.raises(lane.LaneEligibilityError, match=match):
            _parse_table(broken)

def test_v77_platform_decoder_enforcement_and_producer_apis():
    for structure, bad_decoder in (("dense", "native_window_gemm_f16"), ("routed_moe", "native_window_moe_compact_f16")):
        broken = _installed_payload()
        next(c for c in broken["lane_eligibility"]["cells"]
             if c["family"] == "TESSERA_E4M3_K1" and c["structure"] == structure)["executes"][0]["decoder"] = bad_decoder
        with pytest.raises(lane.LaneEligibilityError, match="does not match platform 'sm_121'"):
            _parse_table(broken)
    assert metadata.REGDIRECT_LIBRARY == "tessera_regdirect_routed"
    assert metadata.routed_native_library("TESSERA_FP8", {"activation_contract": FP8_T2, "native_library": metadata.REGDIRECT_LIBRARY}, "test") == metadata.REGDIRECT_LIBRARY
    with pytest.raises(ValueError, match="tessera_regdirect_routed"):
        metadata.routed_native_library("TESSERA_FP8", {"activation_contract": FP8_T2, "native_library": "e4m3mma"}, "test")
    assert e4m3_operands.decoder_matches_platform("native_window_gemm_f16", "sm_80") and e4m3_operands.decoder_matches_platform("native_window_moe_compact_f16", "sm_86")
    assert not e4m3_operands.decoder_matches_platform("native_window_gemm_f16", "sm_121")
    assert e4m3_operands.decoder_matches_platform("native_routed_regdirect_e4m3_t2", "sm_121") and not e4m3_operands.decoder_matches_platform("native_routed_regdirect_e4m3_t2", "sm_89")
