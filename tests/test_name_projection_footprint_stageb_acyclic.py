"""Keep name projection, source storage and the Stage B catalog below their callers."""
import json
from pathlib import Path

import pytest

from prismaquant import decision_units, footprint, joint_catalog_extension, joint_stageb_resources
from prismaquant import name_projection, source_format_contracts
from tools.ci.gate_select import dependencies


def _imports(module):
    path = module.__name__.replace(".", "/") + ".py"
    names, _ = dependencies(Path(module.__file__).read_text(), path, production=True)
    return names


@pytest.mark.parametrize("source, target", [
    (name_projection, decision_units),
    (source_format_contracts, footprint),
    (joint_stageb_resources, joint_catalog_extension),
])
def test_direct_import_is_absent(source, target):
    assert target.__name__ not in _imports(source), f"{source.__name__} imports {target.__name__}"


def test_shared_modules_are_singletons_and_do_not_import_the_pricing_cycle():
    from prismaquant import joint_catalog_schema, source_dtype_payload

    root = Path(__file__).resolve().parents[1]
    members = json.loads((root / "tools/ci/cycle_members.json").read_text())["members"]
    pricing = {p[:-3].replace("/", ".").removesuffix(".__init__") for p, entry in members.items()
               if entry["target"] == "//:prismaquant/activation_fair_pricing_cycle"}
    assert joint_catalog_schema.__name__ in _imports(joint_stageb_resources)
    for module in (joint_catalog_schema, source_dtype_payload):
        assert module.__name__.replace(".", "/") + ".py" not in members
        assert _imports(module).isdisjoint(pricing)


def test_block_and_source_payload_keep_their_public_imports():
    from prismaquant import source_dtype_payload

    block = decision_units.block_id_from_qname
    assert block is name_projection.block_id_from_qname
    name = "layers.invalid.layers.007.mlp.weight"
    assert block(name) == name_projection.NameProjection(object()).block_id(name) == "layers.invalid.layers.007"
    payload = footprint.plain_source_dtype_tensor_payload_breakdown
    assert payload is source_format_contracts.plain_source_dtype_tensor_payload_breakdown
    assert payload is source_dtype_payload.plain_source_dtype_tensor_payload_breakdown
    assert footprint._ST_DTYPE_BYTES is source_dtype_payload._ST_DTYPE_BYTES
    assert payload(" fp16 ", (2, 3)) == dict(source_dtype="F16", shape=[2, 3], params=6,
                                            tensor_payload_bytes=12, element_storage_bytes=2)


def test_catalog_exports_and_reader_contracts():
    from prismaquant import joint_catalog_schema as schema

    extension = joint_catalog_extension
    for name in ("CATALOG_SCHEMA_V1", "CATALOG_SCHEMA_V2", "CATALOG_SCHEMAS", "catalog_sources",
                 "catalog_view", "extended_roster", "hessian_references", "_json", "_require", "_same"):
        assert getattr(extension, name) is getattr(schema, name)
    catalog = dict(schema=schema.CATALOG_SCHEMA_V1, format="X", cells=[{"format": "X"}], cost={"path": "cost"})
    assert extension.catalog_view(catalog) == dict(formats=("X",), cell_sources=[0], carried_from=[],
                                                 sources=[{"cost": {"path": "cost"}, "anchor_journal": None,
                                                           "reseal_proof": None}])
    assert extension.extended_roster(["A", "BF16"], ["C", "B"]) == ("A", "B", "C", "BF16")
    contract = {"formats": [dict(family="X", kind="tessera_wire", grid="G", reader_rate_step_q256=1,
                                 reader_rate_range_q256=[4, 8], attested_wire=[{"span": 1, "q256": 4}])]}
    expected = {"grid": "G", "span": 1, "q256": 7}
    assert extension.added_format_recipe("X_R7", contract=contract) == expected
    assert schema.added_format_recipe("X_R7", read_contract=lambda: contract) == expected
    with pytest.raises(ValueError, match="overlay measured H capture_sha256 differs"):
        extension._overlay_hessian_commitments({}, {})
