"""#2777: refuse incomplete compiled populations and replaced contract bytes."""
from dataclasses import replace
import hashlib
import json

import pytest

from lane_table_fixtures import (
    _installed_contract, down_convert_lane_table, lane_cells_on_one_image,
    project_lane_cells_onto_structures,
)
from prismaquant import tessera_runtime_contract as runtime
from prismaquant.lane_eligibility import ServingContext


def test_pinned_publisher_has_no_complete_compiled_population():
    from prismaquant import tessera_serving_runtime_pin as pins

    pin = pins.load_tessera_serving_runtime_pin()
    parsed = runtime.read_tessera_contract(
        str(runtime.contract_path()), pin.contract_sha256, pin.commit)
    assert parsed.cells
    assert set(parsed.regimes) == {"decode", "batch"}
    queries = dict.fromkeys(
        (cell.family, rate, ServingContext(
            platform=cell.platform, structure=cell.structure,
            residency=residency, runtime_image=cell.runtime_image, execution_mode="eager"))
        for cell in parsed.cells for rate in cell.rungs_q256 for residency in cell.residency_modes
    )
    eager_populations = 0
    for family, rate, context in queries:
        eager_populations += bool(parsed.native_cells(family, rate, serving_context=context))
        assert parsed.native_cells(
            family, rate, serving_context=replace(context, execution_mode="compiled")) == ()
    assert eager_populations > 0


def test_explicit_publisher_reader_refuses_replaced_bytes(tmp_path):
    payload = down_convert_lane_table(
        project_lane_cells_onto_structures(
            lane_cells_on_one_image(_installed_contract(), family="TESSERA_E2M1_K2"),
            ("dense", "routed_moe")),
        "tessera.lane-eligibility.v5",
    )
    for cell in payload["lane_eligibility"]["cells"]:
        cell["runtime"] = {
            "image": "example/runtime@sha256:" + "a" * 64,
            "execution_modes": ["eager", "compiled"] if cell["regime"] == "batch" else ["eager"],
        }
        if cell["family"] == "TESSERA_E4M3_K1":
            cell["rungs_q256"] = [768, 1024]
    path = tmp_path / "synthetic-contract.json"
    raw = json.dumps(payload).encode()
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    parsed = runtime.read_tessera_contract(str(path), digest, "synthetic-publisher")
    assert parsed.sha256 == digest
    payload["lane_eligibility"]["cells"][0]["runtime"]["execution_modes"].append("compiled")
    path.write_text(json.dumps(payload))
    with pytest.raises(runtime.TesseraContractError, match="declared digest"):
        runtime.read_tessera_contract(str(path), digest, "synthetic-publisher")
