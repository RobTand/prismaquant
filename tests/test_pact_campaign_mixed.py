"""CPU campaign fixtures. One worker prices at most two experts per routed stack."""
from types import SimpleNamespace

import pytest

from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.pact_campaign_io import write
from prismaquant.pact_campaign_select import unit_structures
from tests.pact_v2_fixtures import BF


def test_mixed_energy_replays_the_signed_group_residual():
    from prismaquant.pact_campaign_mixed import replay_energy

    assignment = {"q": "EXL3_K4", "v": "BF16"}
    costs = {"q": {"EXL3_K4": {"energy_mJ": {"decode": 6}}},
             "v": {"BF16": {"energy_mJ": {"decode": 3}}}}
    group = dict(members=["q", "v"], psi_energy_mJ={"bf16+mul1": {"decode": "-1/2"}})
    assert replay_energy(assignment, costs, [group]) == {"decode": 8.5}
    del group["psi_energy_mJ"]["bf16+mul1"]
    with pytest.raises(ValueError, match="group energy UNMEASURED"):
        replay_energy(assignment, costs, [group])


def test_legacy_frames_cannot_replace_a_measured_option():
    from prismaquant.pact_campaign_mixed import modeled_frame, wire_cells

    with pytest.raises(ValueError, match="legacy fused frames are retired"):
        wire_cells("q", {}, {}, (), {}, {}, {}, {})
    with pytest.raises(ValueError, match="cannot replace a measured PQX option"):
        modeled_frame({}, ["q"], {}, {}, "q", 1)


@pytest.mark.parametrize("order", [("routed_moe", "dense"), ("dense", "routed_moe")])
def test_unit_structures_refuse_conflicting_operator_structures(order):
    ops = {f"op{i}": SimpleNamespace(modules=["m"], structure=s) for i, s in enumerate(order)}
    with pytest.raises(ValueError, match="conflicting structures"):
        unit_structures(ops, {"m": ["u"]})


def test_unit_structures_allow_same_structure_owners_and_skip_unpriced_modules():
    ops = {k: SimpleNamespace(modules=["m", "other"], structure="dense") for k in ("bf16", "e4m3", "e2m1")}
    assert unit_structures(ops, {"m": ["u", "v"]}) == {"u": "dense", "v": "dense"}


def test_adaptive_replay_intersects_captured_rates_with_the_requested_menu(tmp_path):
    from prismaquant.pact_campaign_report import _adaptive_topology, _verified_variant_formats
    def put(name, doc):
        return write(tmp_path, name, codec.encoded(doc))
    fmt = lambda q: BF + f"_R{q}"
    rates = list(map(fmt, (512,640,768,896)))
    topology = put("topology", dict(blocks=[dict(module="m", members=["u"],
                                                  candidate_formats=[[f,f] for f in rates[:3:2]])]))
    plan = dict(topology_sha256=topology["sha256"])
    inputs = dict(continuous=dict(adaptive={}), allowed_formats=rates, topology=topology,
                  plan_inputs=put("plan", plan), image="image")
    doc = dict(schema="prismaquant.pact_continuous_proposals.v1", serving_image="image",
               scope_sha256="s", contract_sha256="c", plan_inputs_sha256=inputs["plan_inputs"]["sha256"],
               qualified_formats={"u":rates}, realized_formats={"m":rates[:3]}, **plan)
    prices = dict(inputs=inputs, input_directory=str(tmp_path), allowed_formats=rates[:3],
                  continuous_proposals=put("round", doc), adaptive_formats=doc["realized_formats"])
    ops = {q:SimpleNamespace(modules=["m"], family=BF, coordinates=(q,), reference_rungs=(q,), candidate=fmt) for q in (512,640,768)}
    bound = SimpleNamespace(scope_digest="s", scope=SimpleNamespace(operators=ops, contract_sha256="c"))
    costs = {"u":dict.fromkeys(rates, {"b2":1})}
    def menu():
        return _adaptive_topology(prices, tmp_path, plan, bound, costs)["blocks"][0]["candidate_formats"]
    assert menu() == [[f,f] for f in rates[:3]]
    assert _verified_variant_formats(prices, set(rates[:3])) == rates[:3]
    costs["u"][rates[1]] = dict(b2=1, wire_health="lost")
    with pytest.raises(ValueError, match="adaptive capture menu differs"):
        menu()
    healthy = rates[:3:2]
    prices["adaptive_formats"] = {"m": healthy}
    prices["continuous_proposals"] = put("healthy", doc | dict(realized_formats=prices["adaptive_formats"]))
    assert menu() == [[f, f] for f in healthy]
    costs["u"][rates[1]] = {"b2": 1}
    prices["adaptive_formats"] = doc["realized_formats"]
    prices["continuous_proposals"] = put("bad", doc | dict(qualified_formats={"u":rates[::2]}))
    with pytest.raises(ValueError, match="unqualified refinement"):
        menu()
