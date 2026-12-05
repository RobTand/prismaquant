"""Check measured launches and operative scales with the installed Tessera runtime."""
from pathlib import Path

from prismaquant.pact_campaign_io import require, serve_runtime_request
from prismaquant.pact_campaign_prices import assemble_prices
from tools.pact_runtime_scales import operative_scales


def launch_agreement(contract, scope, op, phase, fmt, record, image, *, measured=False, m=None):
    from tessera.serving import scheme
    from tessera.export_serving import PAYLOAD_FAMILY_BY_ROUTE, cell_covers_rung
    from tessera.serving.contract import cell_executes, cell_matches_runtime

    route = next(r for r, family in PAYLOAD_FAMILY_BY_ROUTE.items() if family == op.family)
    regime = scheme.regime_of_m(scope.phases[phase].M if m is None else m)
    pair = record["symbol"], record["decoder"]
    require(op.launches[phase] == pair and record["state"] == "served" and record["reason"] is None,
            f"unserved or different launch for {phase}/{fmt}")
    allowed = scheme.launch_pairs(route, structure=op.structure, mode="resident", regime=regime, include_experimental=True)
    require(pair in allowed or (op.structure == "routed_moe" and (scheme.moe_census_symbol_base(pair[0]), pair[1]) in allowed),
            f"dispatcher differs at {phase}/{fmt}")
    definition = next(f for f in contract["formats"] if f["family"] == op.family)
    rung, = set(op.reference_rungs)
    matched = [c["id"] for c in contract["lane_eligibility"]["cells"]
               if c["qualification"] == "device_qualified" and c["requires_plugin"] == "tessera"
               and c["platform"] == record["platform"] and (c["structure"], c["family"], c["regime"]) == (op.structure, op.family, regime)
               and cell_matches_runtime(c, image=image, execution_mode=scope.execution_mode,
                                        activation_contract=op.activation_contract)
               and "TESSERA_SERVE_MODE=resident" in c.get("requires_serve_flags", ()) and not c.get("predicates")
               and cell_covers_rung(c, rung, definition)
               and ("@" not in fmt or c.get("activation_contract") == op.activation_contract)
               and pair in cell_executes(c, q256=rung, entry=definition)]
    result = dict(current_dispatcher_supported=True, strict_qualified_cell_match=bool(matched), cell_ids=matched)
    if measured:
        from tessera.serving.census import cell_launch_agreement

        name, = op.modules
        cells = [c for c in contract["lane_eligibility"]["cells"]
                 if c["qualification"] == "device_qualified" and c["requires_plugin"] == "tessera"]
        agreement, problems = cell_launch_agreement(
            {phase: {name: record}}, cells=cells, formats=contract["formats"], phase_regimes={phase: regime},
            platform=record["platform"], rungs_by_module={name: rung}, families_by_route=PAYLOAD_FAMILY_BY_ROUTE,
            structure=op.structure, runtime_image=image, execution_mode=scope.execution_mode,
            activation_contract=op.activation_contract,
            symbol_alias=scheme.moe_census_symbol_base if op.structure == "routed_moe" else None)
        result.update(agreement=agreement, problems=problems, platform=record["platform"], raw_launch=pair,
                      match_mode="literal_image_and_routed_alias" if op.structure == "routed_moe" else "literal_image_and_launch")
    return result


if __name__ == "__main__":
    serve_runtime_request(lambda r: assemble_prices(r["spec"], Path(r["base"]), Path(r["output"]),
                                                   launch_agreement, operative_scales, replay_recipe=r["replay_recipe"]))
