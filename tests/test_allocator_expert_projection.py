"""The allocation carries what the campaign priced the expert population under.

PrismaQuant #183: the campaign prices the profile-declared per-expert units
under the producer's projection and seals a priced-wire receipt per unit and
rung.  The allocator selects one rung per executed stack; the allocation must
say which population was priced, under which projection, and carry the
receipt of exactly the rung it selected for every projected unit -- so the
export lane can hand the exporter the priced bytes and nothing else.  A
selected rung with no receipt, or a projected unit the allocation does not
place, is refused by name before the layer config is written.
"""
from __future__ import annotations

import hashlib

import pytest

from prismaquant import tessera_expert_projection as tep
from prismaquant.tessera_expert_projection import (
    POPULATION_KEY,
    POPULATION_SCHEMA,
    ExpertProjectionError,
    allocation_expert_projection_block,
    bind_expert_projection,
)

STACK = "model.layers.2.feed_forward.experts"
ROUTER = "model.layers.2.feed_forward.gate"
DENSE = "model.layers.0.self_attn.out_proj"
FMT = "TESSERA_E4M3_K1_R1024"
SHARD = "model.safetensors"
N = 256  # every synthetic unit is N x N: one Tessera superblock square


def _units():
    return [f"{STACK}.{expert}.{role}" for expert in range(2) for role in ("w1", "w3", "w2")]


def _producer_projection() -> dict:
    """A ``tessera.expert_projection.v1`` answer for one two-expert stack."""
    units, tensors = [], {}
    for expert in range(2):
        for role, projection, group in (("w1", "gate_proj", "w13"), ("w3", "up_proj", "w13"),
                                        ("w2", "down_proj", "w2")):
            tensor = f"{STACK}.{expert}.{role}.weight"
            units.append({
                "tensor": tensor, "wire": f"{STACK}.{expert}.{role}.wire",
                "source_tensor": tensor, "source_layout": tep.SOURCE_LAYOUT_UNPACKED,
                "source_slice": {"expert": expert, "selector": "whole", "transpose": False},
                "expert": expert, "projection": projection, "group": group,
                "rows": N, "cols": N,
            })
            tensors[tensor] = SHARD
    return {
        "schema": tep.PROJECTION_SCHEMA,
        "stacks": {STACK: {"source_layout": tep.SOURCE_LAYOUT_UNPACKED, "grid": "E4M3",
                           "q256": 1024, "experts": 2, "units": units}},
        "source": {"config_sha256": "c" * 64, "auxiliary_sha256": {},
                   "files": {SHARD: "f" * 64}, "tensors": tensors},
    }


def _receipt(name: str, unit: dict, fmt: str = FMT) -> dict:
    """A producer ``make_unit_record`` receipt for ``name`` at ``fmt``."""
    from prismaquant.tessera_formats import parse_tessera_format_name
    family, q256 = parse_tessera_format_name(fmt)
    blob = hashlib.sha256(f"{name}:{fmt}".encode()).digest() * 4
    return {
        "file": name.replace(".", "__") + f"__{fmt}.tessera",
        "blob_sha256": hashlib.sha256(blob).hexdigest(), "blob_bytes": len(blob),
        "identity": {
            "schema": "tessera.cached_unit_inputs.v1", "unit": name,
            "recipe": {"grid": family.payload_grid().name, "q256": int(q256)},
            "projection": {key: unit[key] for key in tep.UNIT_IDENTITY_KEYS},
        },
    }


def _population() -> dict:
    return {
        "schema": POPULATION_SCHEMA, "layer_stride": 1,
        "enumerated": {"dense": [DENSE], "routed_experts": _units()},
        "unpriced": {"dense": {}, "routed_experts": {}},
        "priced": {"dense": [DENSE], "routed_experts": _units(),
                   "packed_parameters": {f"{STACK}.gate_up_proj": [2, 2 * N, N],
                                         f"{STACK}.down_proj": [2, N, N]},
                   "stacks": [STACK]},
        "omitted": {"dense_outside_layer_stride": [], "packed_outside_layer_stride": {},
                    "pinned": [ROUTER]},
        "counts": {"dense_priced": 1, "routed_experts_priced": 6, "dense_omitted": 0,
                   "packed_omitted": 0, "pinned": 1},
    }


# ---------------------------------------------------------------------------
# main()'s wiring
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("selected", [None, FMT, "NVFP4"])
def test_allocation_requires_explicit_bf16_for_unpriced_campaign_unit(selected):
    payload = {"provenance": {POPULATION_KEY: _unpriced_population()}}
    assignment = {} if selected is None else {DENSE: selected}
    with pytest.raises(ExpertProjectionError, match="unpriced.*BF16"):
        allocation_expert_projection_block(payload, assignment)


def test_allocation_records_explicit_bf16_retention_for_unpriced_campaign_unit():
    population = _unpriced_population()
    payload = {"provenance": {POPULATION_KEY: population}}
    block = allocation_expert_projection_block(payload, {DENSE: "BF16"})
    assert block[POPULATION_KEY]["retained_bf16"] == [DENSE]
    assert "retained_bf16" not in population


def _unpriced_population():
    return {"schema": POPULATION_SCHEMA, "layer_stride": 1,
            "enumerated": {"dense": [DENSE], "routed_experts": [],
                           "packed_parameters": {}, "stacks": []},
            "priced": {"dense": [], "routed_experts": [],
                       "packed_parameters": {}, "stacks": []},
            "unpriced": {"dense": {DENSE: "no_admitted_menu"}, "routed_experts": {}},
            "omitted": {"dense_outside_layer_stride": [],
                        "packed_outside_layer_stride": {}, "pinned": []},
            "counts": {"dense_priced": 0, "routed_experts_priced": 0,
                       "dense_unpriced": 1, "routed_experts_unpriced": 0,
                       "dense_omitted": 0, "packed_omitted": 0, "pinned": 0}}


def test_allocation_refuses_claimed_prices_without_rows():
    population = _unpriced_population()
    population["priced"]["dense"] = [DENSE]
    population["unpriced"]["dense"] = {}
    with pytest.raises(ExpertProjectionError, match="disagree.*cost rows"):
        allocation_expert_projection_block({"provenance": {POPULATION_KEY: population}}, {})


def test_allocation_refuses_overlapping_priced_and_unpriced_units():
    population = _unpriced_population()
    population["priced"]["dense"] = [DENSE]
    payload = {"provenance": {POPULATION_KEY: population},
               "costs": {DENSE: {FMT: {"output_mse": 0.1}}}}
    with pytest.raises(ExpertProjectionError, match="must be disjoint"):
        allocation_expert_projection_block(payload, {DENSE: "BF16"})


def test_allocation_refuses_stripped_unpriced_disposition():
    population = _unpriced_population()
    population["unpriced"]["dense"] = {}
    with pytest.raises(ExpertProjectionError, match="enumerated.dense.*priced and unpriced"):
        allocation_expert_projection_block({"provenance": {POPULATION_KEY: population}}, {})


def test_allocation_preserves_legacy_population_receipts():
    population = _population()
    population["schema"] = tep.LEGACY_POPULATION_SCHEMA
    population.pop("unpriced")
    payload = {"provenance": {POPULATION_KEY: population}}
    assert allocation_expert_projection_block(payload, {}) == {POPULATION_KEY: population}


def test_allocation_refuses_v2_without_unpriced_disposition():
    population = _population()
    population.pop("unpriced")
    with pytest.raises(ExpertProjectionError, match="explicit unpriced"):
        allocation_expert_projection_block({"provenance": {POPULATION_KEY: population}}, {})


# ---------------------------------------------------------------------------
# The block itself: the refusals main() cannot reach through the real solver
# ---------------------------------------------------------------------------
def test_block_is_empty_for_a_stock_table(tmp_path):
    assert allocation_expert_projection_block({"costs": {}, "formats": []}, {}) == {}
    assert allocation_expert_projection_block(
        {"costs": {}, "formats": [], "provenance": {"cost_mode": "x"}}, {}) == {}


def test_expert_projection_refuses_an_empty_config_digest():
    projection = _producer_projection()
    declared = {STACK: {name: (N, N) for name in _units()}}
    bound = bind_expert_projection(projection, declared=declared)
    assert set(bound[STACK]) == set(_units())

    projection["source"]["config_sha256"] = ""
    with pytest.raises(ExpertProjectionError) as exc:
        bind_expert_projection(projection, declared=declared)
    assert str(exc.value) == "producer projection source.config_sha256 must be a sha256"
