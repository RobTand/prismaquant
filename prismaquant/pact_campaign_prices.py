"""Bind measured B2, isolated latency, resident storage and actual wire frames to one schedule."""
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction
from math import isfinite, prod

from .commingling_receipt import load_commingling_penalties
from .digests import DIRECT_ASCII_STRICT as codec
from .pact_campaign_io import (
    catalog_record, pin, pinned_bytes, read_pin, recorded_wave2c, recorded_wave2c_runtime,
    require, require_campaign_runtime, require_plan_serving_image, role_digest, source_model_accounting, wire_roles, write,
)
from .pact_campaign_plan import deployed, is_output_head, local_geometry, require_launch_geometry
from .pact_v2_schedule_builder import BlockTopology, EdgeTopology, ModelTopology, build_physical_schedule


def frame_identity(info, scales):
    return dict(roles_sha256=codec.sha256(info["roles"]), operative_scales=scales)


def priced_frame_identities(priced, modules):
    identities = {}
    for name, info in modules.items():
        frame = priced["frames"][f"{info['format']}/{name}"]
        identities[name] = {key: frame[key] for key in ("roles_sha256", "operative_scales")}
    return identities


def bind_static_costs(info, units, costs, scale_ref, scales):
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
                from .nvfp4_activation_contract import ServedQuantizerIdentity
                registered = ServedQuantizerIdentity.from_registered_record(doc.get("served_quantizer"))
                require(quantizer in (None, registered), "B2 shards used different served quantizers")
                quantizer = registered
        for unit, formats in doc["per_unit"].items():
            require(not costs[unit].keys() & formats.keys(), f"duplicate B2 prices for {unit}")
            costs[unit].update(formats)
    return costs


def subset_priced_schedule(schedule, allowed, *, fixed_formats=()):
    require(isinstance(allowed, list) and allowed and all(isinstance(fmt, str) for fmt in allowed),
            "allowed_formats requires a non-empty list of strings")
    allowed_set = set(allowed)
    require(len(allowed_set) == len(allowed), "allowed_formats requires unique strings")
    menus = schedule["blocks"]
    universe = {fmt for menu in menus for option in menu for fmt in option["assignment"].values()}
    unknown = allowed_set - universe - set(fixed_formats)
    require(not unknown, f"unknown allowed_formats: {sorted(unknown)}")
    blocks = [[option for option in menu if allowed_set.issuperset(option["assignment"].values())] for menu in menus]
    for menu, subset in zip(menus, blocks, strict=True):
        require(subset, f"no allowed candidate for block {sorted(menu[0]['assignment'])}")
    return schedule | {"blocks": blocks}


def assemble_prices(spec, base, output, launch_agreement, operative_scales, *, replay_recipe=None):
    topo_doc = read_pin(base, spec["topology"]) if "topology" in spec else None
    planned = ModelTopology.from_json(topo_doc) if "topology" in spec else None
    pinned = {m: fmt for m, fmt in planned.fixed_wire_manifest.items() if fmt != "PASSTHROUGH"} if planned else {}
    if "allowed_formats" in spec:
        for module, fmt in pinned.items():
            require(fmt in spec["allowed_formats"], f"fixed Tessera frame {module} uses excluded format {fmt}")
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

    historical = recorded_wave2c(replay_recipe) and spec == (replay_recipe["price"] | {
        k: replay_recipe[k] for k in ("scope", "receipt")})
    _, cells, contract, image = require_campaign_runtime(
        receipt.scope.tessera_commit, receipt.scope.contract_sha256, receipt.scope.serving_source_sha256,
        receipt.scope.runtime_image_digest, image=spec["image"],
        contract_raw=pinned_bytes(base, spec["runtime_contract"]), require_installed=True,
        recorded_runtime=recorded_wave2c_runtime(replay_recipe) if historical else None)
    plan_ref = spec.get("plan_inputs")
    require(historical or plan_ref is not None, "current prices require the Stage 2 plan")
    inputs = read_pin(base, plan_ref) if plan_ref is not None else {}
    if plan_ref is not None:
        require(receipt.scope.profile_sha256 == plan_ref["sha256"], "price plan differs from Stage 2")
    if not historical:
        require_plan_serving_image(inputs, image, contract=contract)
        require(inputs["tensor_parallel"] == degree, "price inputs differ from tensor parallel degree")
    if planned:
        require(inputs["topology_sha256"] == spec["topology"]["sha256"], "price inputs differ from topology")
    costs = cost_table(spec, base, receipt, replay_recipe=replay_recipe)
    catalog_doc = read_pin(base, spec["catalog"])
    catalog = catalog_doc["catalog"]
    protocol = evidence("protocol")
    cycles = protocol["trial_isolated_stream_prime_cycles"]
    require(cycles == protocol["census_isolated_stream_prime_cycles"] and int(cycles) > 0, "invalid stream priming")
    trace = evidence(spec["trial_evidence"])
    edges = trace["edges"]
    legacy_order = [edges[0][1], *(e[2] for e in edges)] if edges else []
    order = trace.get("order", legacy_order)
    require(order and [(e[1], e[2]) for e in edges] == list(zip(order, order[1:])),
            "disconnected measured trace")
    require(len(set(order)) == len(order), "repeated block in measured trace")
    fixed_frames = {}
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
    head_plan = {"output_head_tensor": "lm_head.weight"} if historical else inputs
    for (arm, rank), census_key in sorted(wanted.items()):
        census = evidence(census_key)
        manifest = evidence(f"manifest/{arm}")
        modules = manifest["modules"] if historical else deployed(inputs, topo_doc, manifest)[0]
        head = next((name for name, info in modules.items() if is_output_head(info, head_plan)), None)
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
            roles = info["roles"] if historical else info["source_roles"]
            units = (tuple(r["tensor"].removesuffix(".weight") for r in roles) if historical
                     else tuple(info["member_order"]))
            require(units == op.role_order, f"operator role order differs at {module}")
            if not historical:
                rows, shape = local_geometry(info, inputs)
                require(tuple(rows) == op.role_rows and shape[1] == op.columns, f"rank geometry differs for {key}")
                info["local_shape"] = shape
                require(info["contract"] == op.activation_contract, f"operator activation contract differs for {key}")
            for phase in phases:
                rec = census["launch_records"][phase][module]
                pair = rec["symbol"], rec["decoder"]
                require(pair == op.launches[phase] and rec["state"] == "served" and rec["reason"] is None,
                        f"unserved launch {phase}/{key}")
                existing = qualified.setdefault(key, {})
                if not historical or phase not in existing:
                    shape = receipt.scope.phases[phase]
                    m = shape.batch_size if module == head else shape.M
                    if not historical:
                        require_launch_geometry(module, info, rec, m)
                    match = launch_agreement(contract, receipt.scope, op, phase, fmt, rec, image,
                                             measured=not historical, m=m, cells=cells)
                    if not historical:
                        require(match["agreement"]["agrees"] is True and not match["problems"],
                                f"unqualified measured launch for {key}/{phase}")
                    require(existing.setdefault(phase, match) == match, f"cell qualification differs for {key}/{phase}")
            if not historical:
                scales = census.get("operative_scales", {}).get(module)
                require(operative_scales(info) == scales,
                        f"physical activation scales differ from Stage 2 at {module}")
                identity = frame_identity(info, scales)
                measured = proofs.setdefault(label, identity.copy())
                require(all(measured[k] == v for k,v in identity.items()), "same frame has different producer roles or activation scales")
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
            if not historical:
                bind_static_costs(info, units, costs, catalog_doc.get("input_scales"), scales)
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
    accounting = dict(source_model_accounting(inputs), fixed_source_bytes=inputs.get("fixed_source_bytes")) if inputs else {}
    raw_schedule = priced.raw_bytes
    if "allowed_formats" in spec:
        raw_schedule = codec.encoded(subset_priced_schedule(priced.schedule, spec["allowed_formats"], fixed_formats=pinned.values()))
        accounting["allowed_formats"] = spec["allowed_formats"]
    schedule = write(output, "schedule.json", raw_schedule)
    write(output, "prices.json", codec.encoded(dict(schedule=schedule, scope_digest=receipt.scope_digest,
        inputs=spec, input_directory=str(base), fixed_frames=fixed_frames, shared_bf16_bytes=shared, quantizable_params=sum(prod(s) for s in geometry.values()), uniform_endpoints=endpoints,
        cell_launch_agreement=qualified, frames=proofs, rank_wire_bytes=rank_wire, members=members,
        stock=fixed_owners, decode_once=scope["tessera_e4m3_decode_once"], **accounting)))
