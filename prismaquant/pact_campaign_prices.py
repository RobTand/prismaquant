"""Bind measured B2, isolated latency, resident storage and actual wire frames to one schedule."""
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction
from math import isfinite, prod

from .commingling_receipt import load_commingling_penalties
from .digests import DIRECT_ASCII_STRICT as codec
from .pact_campaign_io import catalog_record, pin, read_pin, require, role_digest, wire_roles, write
from .pact_v2_schedule_builder import BlockTopology, EdgeTopology, ModelTopology, build_physical_schedule


def operative_scales(info, physical=None):
    from .activation_operators import requires_input_global_scale
    if not requires_input_global_scale(info["contract"]):
        return
    if "source_layout" in info:
        import torch
        from tessera.serving.nvfp4_moe_route import _static_input_global

        grouped = defaultdict(list)
        for role in info["source_roles"]:
            grouped[role["group"]].append(role["input_global_scale"] if physical is None else physical[role["wire"]])
        require(grouped.keys() == {"w13", "w2"}, "incomplete routed activation scales")
        return {k:_static_input_global(torch.tensor(values,dtype=torch.float32), "cpu").item()
                for k,values in grouped.items()}
    return {"dense": info["input_global_scale"] if physical is None else physical[info["source_module"] + ".wire_bytes"]}


def checkpoint_scales(checkpoint, mapping, modules):
    from safetensors import safe_open
    from tessera.serving_parts import wire_input_scale_key
    from .activation_operators import requires_input_global_scale

    expected = {name: info for name, info in modules.items() if requires_input_global_scale(info["contract"])}
    files = defaultdict(dict)
    for info in expected.values():
        wires = ([r["wire"] for r in info["source_roles"]] if "source_layout" in info
                 else [info["source_module"] + ".wire_bytes"])
        for wire in wires:
            key = wire_input_scale_key(wire)
            files[mapping[key]][key] = wire
    values = {}
    for filename, keys in files.items():
        with safe_open(checkpoint / filename, framework="pt", device="cpu") as shard:
            for key, wire in keys.items():
                require(shard.get_slice(key).get_dtype() == "F32", f"invalid activation scale dtype at {key}")
                value = shard.get_tensor(key).item()
                require(isfinite(value) and value > 0, f"invalid physical activation scale at {key}")
                values[wire] = value
    measured = {name: operative_scales(info, values) for name, info in expected.items()}
    require(all(measured[name] == operative_scales(info) for name, info in expected.items()),
            "physical activation scales differ from the served manifest")
    return measured


def frame_identity(info):
    return dict(roles_sha256=codec.sha256(info["roles"]), operative_scales=operative_scales(info))


def bind_static_costs(info, units, costs, scale_ref):
    scales = operative_scales(info)
    if scales is None:
        return
    served = ([scales[role["group"]] for role in info["source_roles"]] if "source_layout" in info
              else [scales["dense"]] * len(units))
    for unit, scale in zip(units, served, strict=True):
        cell = costs[unit][info["format"]]
        require(scale_ref and cell.get("input_scales_sha256") == scale_ref["sha256"]
                and isfinite(scale) and scale > 0 and cell.get("input_global_scale") == scale,
                f"B2 activation scale differs from catalog or served export at {unit}")


def cost_table(spec, base, receipt, *, replay_recipe=None):
    from .joint_served_activation import static_activation_contract_for
    from .native_execution_contract import require_registered_reference
    from .pact_campaign_io import recorded_wave2c
    historical = recorded_wave2c(replay_recipe) and spec == (replay_recipe["price"] | {
        k: replay_recipe[k] for k in ("scope", "receipt")})
    costs = defaultdict(dict)
    protocol = quantizer = None
    for ref in spec["sensitivity"]:
        doc = read_pin(base, ref)
        require(doc.get("plan_inputs_sha256") == receipt.scope.profile_sha256 or historical and "plan_inputs_sha256" not in doc,
                "B2 teacher plan differs from Stage 2")
        require(doc["weights_sha256"] == receipt.scope.checkpoint_sha256
                and doc["routing_traces_sha256"] == receipt.scope.routing_trace_sha256
                and doc["fit_ids_sha256"] == receipt.evidence["fit_ids"].sha256, "B2 calibration scope differs")
        current = tuple(doc[k] for k in ("total_seqs", "k_probes", "seed_base", "seq_len",
                                         "token_scope", "probe_distribution", "temperature", "components"))
        require(protocol in (None, current), "B2 components used different probes")
        protocol = current
        if not historical:
            formats = {fmt for choices in doc["per_unit"].values() for fmt in choices}
            if any(static_activation_contract_for(fmt) for fmt in formats):
                registered = doc.get("served_quantizer")
                require_registered_reference(registered)
                require(quantizer in (None, registered), "B2 shards used different served quantizers")
                quantizer = registered
        for unit, formats in doc["per_unit"].items():
            require(not costs[unit].keys() & formats.keys(), f"duplicate B2 prices for {unit}")
            costs[unit].update(formats)
    return costs


def launch_agreement(contract, scope, op, phase, fmt, record, image, *, measured=False):
    from tessera.serving import scheme
    from tessera.serving.contract import PAYLOAD_FAMILY_BY_ROUTE, cell_covers_rung, cell_executes, cell_matches_runtime

    route = next(r for r, family in PAYLOAD_FAMILY_BY_ROUTE.items() if family == op.family)
    m = scope.phases[phase].M
    regime = scheme.regime_of_m(m)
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
               and cell_matches_runtime(c, image=image, execution_mode=scope.execution_mode)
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


def price(spec, base, output, *, replay_recipe=None):
    source = pin(base, spec["receipt"])
    scope = read_pin(base, spec["scope"])
    receipt = load_commingling_penalties(source.path, expected_sha256=source.sha256, expected_scope=scope,
                                         evidence_root=source.path.parent)
    degree = receipt.scope.tensor_parallel
    require(scope["tessera_serve_mode"] == "resident"
            and receipt.inventory_basis == "resident_tensors", "prices require a full rank-local resident census")
    ev = receipt.evidence
    def evidence(key):
        ref = ev[key]
        return read_pin(source.path.parent, {"path": ref.path, "sha256": ref.sha256})

    contract = read_pin(base, spec["runtime_contract"])
    require(scope["contract_sha256"] == spec["runtime_contract"]["sha256"]
            and spec["image"].endswith("@" + scope["runtime_image_digest"]), "runtime contract or image differs")
    from tessera.serving.contract import contract_path
    from .digests import file_sha256hex
    require(file_sha256hex(contract_path()) == scope["contract_sha256"], "installed runtime contract differs")
    costs = cost_table(spec, base, receipt, replay_recipe=replay_recipe)
    catalog_doc = read_pin(base, spec["catalog"])
    catalog = catalog_doc["catalog"]
    protocol = evidence("protocol")
    cycles = protocol["trial_isolated_stream_prime_cycles"]
    require(cycles == protocol["census_isolated_stream_prime_cycles"] and int(cycles) > 0, "invalid stream priming")
    edges = evidence(spec["trial_evidence"])["edges"]
    require(edges and all(a[2] == b[1] for a, b in zip(edges, edges[1:])), "disconnected measured trace")
    order = [edges[0][1], *(e[2] for e in edges)]
    require(len(set(order)) == len(order), "repeated block in measured trace")
    topo_doc = read_pin(base, spec["topology"]) if "topology" in spec else None
    planned = ModelTopology.from_json(topo_doc) if topo_doc else None
    pinned = {m: fmt for m, fmt in planned.fixed_wire_manifest.items() if fmt != "PASSTHROUGH"} if planned else {}
    fixed_frames = {}
    inputs = read_pin(base, spec["plan_inputs"]) if planned else {}
    if planned:
        require(inputs["topology_sha256"] == spec["topology"]["sha256"] and inputs["tensor_parallel"] == degree
                and receipt.scope.profile_sha256 == spec["plan_inputs"]["sha256"],
                "price inputs differ from topology or tensor parallel degree")
    shared = inputs.get("shared_files", {}).get("payload_bytes", 0)
    names = {k.removeprefix("manifest/") for k in ev if k.startswith("manifest/")}
    wanted = {(arm, rank): f"census/{arm}" + (f"/rank-{rank}" if degree > 1 else "")
              for arm in names for rank in range(degree)}
    require(set(wanted.values()) == {k for k in ev if k.startswith("census/")}, "unpaired rank census evidence")
    rank_wire = defaultdict(dict)
    phases = tuple(receipt.scope.phases)
    wire, members, geometry, structures, proofs, qualified, endpoints = {}, {}, {}, {}, {}, {}, {}
    synchronous = evidence("synchronous_isolated") if "synchronous_isolated" in ev else None
    require(synchronous is not None or degree == 1 and not planned, "missing synchronous isolated draws")
    times = defaultdict(list)
    for (arm, rank), census_key in sorted(wanted.items()):
        census = evidence(census_key)
        manifest = evidence(f"manifest/{arm}")
        modules = manifest["modules"]
        if planned:
            from .pact_campaign_plan import deployed, local_geometry
            modules, _ = deployed(inputs, topo_doc, manifest)
        require(census["arm"] == arm and census["checkpoint_manifest_sha256"] == ev[f"manifest/{arm}"].sha256
                and census["isolated_stream_prime_cycles"] == cycles
                and set(modules) == set(order) | pinned.keys(), f"manifest or census differs for {arm}")
        if degree > 1:
            producer = evidence(f"export/{arm}")
            frames = producer["rank_frames"][rank]
            require(census["export_binding_sha256"] == ev[f"export/{arm}"].sha256
                    and producer["manifest_sha256"] == ev[f"manifest/{arm}"].sha256
                    and producer["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"]
                    and census["rank_frames_sha256"] == codec.sha256(frames) and frames.keys() == modules.keys()
                    and census["rank_wire_bytes"] == {m:sum(f["bytes"] for f in by_key.values())
                                                       for m,by_key in frames.items()}, "different producer rank frames")
        arm_formats = {}
        for key, operator in census["operators"].items():
            op = receipt.scope.operators[key]
            module, = op.modules
            fmt = op.candidate(op.reference_rungs[0])
            label = f"{fmt}/{module}"
            require(op.rank == rank and key == (f"rank{rank}/{label}" if rank else label) and operator["role_order"] == list(op.role_order), f"wrong operator {key}")
            info = modules[module]
            for phase in phases:
                rec = census["launch_records"][phase][module]
                pair = rec["symbol"], rec["decoder"]
                require(pair == op.launches[phase] and rec["state"] == "served" and rec["reason"] is None,
                        f"unserved launch {phase}/{key}")
                existing = qualified.setdefault(key, {})
                if planned or phase not in existing:
                    match = launch_agreement(contract, receipt.scope, op, phase, fmt, rec, spec["image"], measured=bool(planned))
                    require(existing.setdefault(phase, match) == match, f"cell qualification differs for {key}/{phase}")
            if planned:
                rows, shape = local_geometry(info, inputs["rank_shapes"])
                require(tuple(rows) == op.role_rows and shape[1] == op.columns, f"rank geometry differs for {key}")
                identity = frame_identity(info)
                require(identity["operative_scales"] == census.get("operative_scales", {}).get(module),
                        f"physical activation scales differ from Stage 2 at {module}")
                measured = proofs.setdefault(label, identity.copy())
                require(all(measured[k] == v for k,v in identity.items()), "same frame has different producer roles or activation scales")
            roles = info["source_roles"] if planned else info["roles"]
            units = tuple(info["member_order"]) if planned else tuple(r["tensor"].removesuffix(".weight") for r in roles)
            require(units == op.role_order, f"operator role order differs at {module}")
            for unit, role in zip(units, roles, strict=True):
                records = wire_roles(catalog_record(catalog, fmt, unit))
                require(role["cached_blob_sha256"] == role_digest([r["blob_sha256"] for r in records]),
                        f"exported and cached roles differ for {unit}/{fmt}")
            if module in pinned:
                frame = info["container_bytes"]
                require(fmt == pinned[module] and frame > 0 and census["wire_container_bytes"][module] == frame
                        and fixed_frames.setdefault(module, frame) == frame, f"fixed frame differs for {key}")
                local = frame if degree == 1 else census["rank_wire_bytes"][module]
                require(local > 0 and rank_wire[label].setdefault(rank, local) == local, "fixed local wire differs")
                continue
            if planned:
                bind_static_costs(info, units, costs, catalog_doc.get("input_scales"))
            require(members.setdefault(module, units) == units, f"arm role orders differ at {module}")
            structures[module] = op.structure
            projected = defaultdict(int)
            for unit, role in zip(units, roles, strict=True):
                entry = costs[unit][fmt]
                cached = wire_roles(catalog_record(catalog, fmt, unit))
                shape = role["rows"], role["cols"]
                require(list(shape) == entry["shape"] and geometry.setdefault(unit, shape) == shape
                        and role["q256"] in op.reference_rungs and isfinite(entry["b2"]) and entry["b2"] >= 0
                        and entry["wire_sha256"] == role_digest([r["source_wire_sha256"] for r in cached]),
                        f"cost or wire differs for {unit}/{fmt}")
                if op.structure == "routed_moe":
                    projected[role["role"]] += role["blob_bytes"]
            frame = info["container_bytes"]
            require(frame > 0 and frame == census["wire_container_bytes"][module] == wire.setdefault((module, fmt), frame)
                    and (not projected or sum(projected.values()) == frame), f"wire frame differs for {key}")
            local_bytes = frame if degree == 1 else census["rank_wire_bytes"][module]
            require(type(local_bytes) is int and local_bytes > 0
                    and rank_wire[label].setdefault(rank, local_bytes) == local_bytes, "rank-local wire differs")
            proofs.setdefault(label, {}).update(container_bytes=frame, projections=dict(projected))
            for phase in phases:
                if rank == 0 and census["placement"]["layout"] != "alternating":
                    ms = synchronous[arm][phase][module] if synchronous is not None else census["isolated"][phase][module]["mean_ms"]
                    value = Fraction(str(ms))
                    require(value > 0, f"invalid isolated time {phase}/{key}")
                    times[phase, label].append(value)
            arm_formats[module] = fmt
        require(set(arm_formats) == set(order), f"incomplete arm {arm}")
        owners = [(k, m) for k, op in census["operators"].items() for m in op["modules"]]
        owners += [(("stock" if not rank else f"rank{rank}/stock"), m) for m in census["fixed_modules"]]
        live = receipt.resident_bytes_by_rank(phase=phases[0], selected=owners)
        total = sum(fixed_frames.values()) + sum(wire[module, fmt] for module, fmt in arm_formats.items())
        require(total == manifest["totals"]["on_disk_bytes"] and live[rank] == census["resident_cuda_bytes"],
                f"wire or resident totals differ for {arm}")
        if census["placement"]["layout"] == "uniform":
            endpoint = endpoints.setdefault(arm, dict(format_by_block=arm_formats, wire_bytes=total,
                                                      resident_by_rank=[0] * degree))
            require(endpoint["format_by_block"] == arm_formats, "rank assignments differ")
            endpoint["resident_by_rank"][rank] = live[rank]

    require(costs.keys() == geometry.keys(), "B2 and producer unit rosters differ")
    stock = [(key, module) for key, op in receipt.scope.operators.items() if op.family == "stock" for module in op.modules]
    fixed_owners = stock + [(key, module) for key, op in receipt.scope.operators.items()
                            for module in op.modules if module in pinned and op.family != "stock"
                            and pinned[module] == op.candidate(op.reference_rungs[0])]
    live_fixed = receipt.resident_bytes_by_rank(phase=phases[0], selected=fixed_owners)
    blocks, losses = [], defaultdict(dict)
    planned_blocks = {b.module: b for b in planned.blocks} if planned else {}
    if planned:
        require(set(planned_blocks) == set(order), "probe trace differs from planned modules")
    for module in order:
        formats = ([fmt for _, fmt in planned_blocks[module].candidate_formats] if planned
                   else spec["candidate_formats"][structures[module]])
        for fmt in formats:
            for unit in members[module]:
                losses[unit][fmt] = costs[unit][fmt]["b2"]
        blocks.append(BlockTopology(0, module, module, members[module], module, module,
                                    candidate_formats=tuple((fmt, fmt) for fmt in formats)))
    topology = ModelTopology(tuple(blocks), tuple(EdgeTopology(e[0], i, i+1) for i,e in enumerate(edges)), fixed_resident=live_fixed)
    if planned:
        ordered = tuple(planned_blocks[module] for module in order)
        require(all(tuple(b.members) == members[b.module] for b in ordered), "producer role order differs from plan")
        topology = replace(planned, blocks=ordered, edges=topology.edges, fixed_resident=live_fixed)
        wire.update({(m, pinned[m]): n for m, n in fixed_frames.items()})
    # The schedule charges each synchronous operator once, at its slowest rank.
    isolated = {k:sum(values) / len(values) for k,values in times.items()}
    priced = build_physical_schedule(topology, receipt, losses, wire,
        {k: str(v) for k, v in isolated.items()}, byte_scope="tsrfuse1_quantizable_container_bytes",
        expected_scope_digest=receipt.scope_digest)
    schedule = write(output, "schedule.json", priced.raw_bytes)
    write(output, "prices.json", codec.encoded(dict(schedule=schedule, scope_digest=receipt.scope_digest,
        inputs=spec, input_directory=str(base), fixed_frames=fixed_frames, shared_bf16_bytes=shared, quantizable_params=sum(prod(s) for s in geometry.values()), uniform_endpoints=endpoints,
        cell_launch_agreement=qualified, frames=proofs, rank_wire_bytes=rank_wire, members=members, stock=fixed_owners, decode_once=scope["tessera_e4m3_decode_once"])))
