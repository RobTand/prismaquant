"""Write the campaign frontier with per-point wire and resident proofs."""
from collections import Counter
from collections.abc import Mapping
from fractions import Fraction
from itertools import groupby
from pathlib import Path

from .commingling_receipt import ComminglingReceipt, exact_receipt_json
from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from .pact_campaign_io import (
    campaign_case_inputs, campaign_json, campaign_label, campaign_solve_json, catalog_record, pin, pinned_bytes, read_pin, recorded_wave2c,
    require, require_spark_host, role_digest, source_model_accounting, wire_roles, write,
)
from .pact_campaign_mixed import require_producer_catalog, frame_key, modeled_frame, wire_cells
from .pact_campaign_plan import deployed, manifest_format
from .pact_platform_tiers import PLATFORM_TIERS, format_family, platform_tier
from .pact_v2_binder import PhysicalSchedule, WorkloadSpec, replay_pareto_v2
from .pact_v2_cli import replay_proposal_bytes
from .pact_v2_promotion import frontier_observations, whole_model_bpp


def file_ref(path):
    return dict(path=str(path.resolve()), byte_count=path.stat().st_size, sha256=file_sha256hex(path))


def _curve_order(row, size):
    return row[size], row["loss_ticks"], row["workload_ticks"], row["point_id"]


def _pareto_curve(rows, loss_scale):
    for basis, size in (("wire", "wire_bytes"), ("resident", "total_resident_bytes")):
        previous_bytes, previous_loss = 0, None
        ordered = sorted(rows, key=lambda row: _curve_order(row, size))
        for budget, points in groupby(ordered, key=lambda row: row[size]):
            group = list(points)
            for row in group:
                row.setdefault("marginal_loss_per_gb", {})[basis] = (
                    None if previous_loss is None else
                    (previous_loss - row["loss_ticks"]) * 10**9 / ((budget - previous_bytes) * loss_scale))
            previous_bytes, previous_loss = budget, group[0]["loss_ticks"]
    return ordered


def _stage3_curve_point(point, frontier, accounting, fixed_wire):
    fixed = accounting["fixed_source_bytes_total"]
    wire = point["wire_bytes"]
    ranks = point["resident_by_rank"]
    resident = sum(ranks)
    counts = dict(total_unique_params=accounting["total_unique_params"],
                  unquantizable_unique_params=accounting["unquantizable_unique_params"],
                  total_disk_bytes=None if fixed is None else wire + fixed, total_resident_bytes=resident)
    quantizable = accounting["quantizable_params"]
    planned = accounting["plan_quantizable_params"]
    reason = None
    try:
        require(planned is None or type(planned) is int and planned == quantizable, "priced parameter count differs")
        frontier_observations({k: v for k, v in counts.items() if v is not None}
                              | {"wire_bytes": wire, "quantizable_params": quantizable}, resident_by_rank=ranks)
    except ValueError:
        reason = "inconsistent_model_accounting"
    if reason is None and counts["total_unique_params"] is not None:
        if counts["unquantizable_unique_params"] is None:
            reason = "missing_unquantizable_unique_params"
        elif planned is None:
            reason = "missing_quantizable_params"
    bpp = whole_model_bpp(counts) if reason is None else dict(
        whole_model_disk_bpp=None, whole_model_resident_bpp=None,
        whole_model_disk_bpp_reason=reason, whole_model_resident_bpp_reason=reason)
    return dict(point_id=point["point_id"], wire_bytes=wire, wire_gb=wire / 10**9, resident_gb=resident / 10**9,
                disk_gb=None if counts["total_disk_bytes"] is None else counts["total_disk_bytes"] / 10**9,
                resident_by_rank=ranks, payload_bpp=8 * (wire - fixed_wire) / quantizable,
                loss_ticks=point["loss"], surrogate_loss=point["loss"] / frontier["loss_scale"],
                workload_ticks=point["workload_ticks"], workload_latency_ms=point["workload_ticks"] / frontier["ticks_per_ms"],
                **counts, **bpp)


def _read_b2(inputs_dir, inputs):
    combined = {}
    for component in inputs["sensitivity"]:
        for unit, row in read_pin(inputs_dir, component)["per_unit"].items():
            prices = combined.setdefault(unit, {})
            require(not prices.keys() & row.keys(), f"duplicate B2 prices for {unit}")
            prices.update(row)
    require(combined, "missing B2 prices")
    return combined


def _realized_wire_formats(prices, schedule, receipt, plan, receipt_dir):
    operators = receipt.scope.operators
    owners = schedule.fixed_owners
    if owners is None:
        block_slots = {(operators[use.operator].rank, use.module) for menu in schedule.blocks
                       for option in menu for use in option.operators}
        owners = [(key, module) for key, op in operators.items() for module in op.modules
                  if (op.rank, module) not in block_slots]
    require(set(owners) == set(map(tuple, prices["stock"])), "fixed frame owners differ")
    frames = prices["fixed_frames"]
    require(isinstance(frames, Mapping) and all(type(n) is int and n > 0 for n in frames.values()),
            "invalid fixed frame size")
    fixed = {}
    for key, module in owners:
        op = operators.get(key)
        require(op and module in op.modules, f"invalid fixed frame owner for {module}")
        if op.family == "stock":
            continue
        require(len(set(op.reference_rungs)) == 1, f"ambiguous fixed frame format for {module}")
        fmt = op.candidate(op.reference_rungs[0])
        require(fixed.setdefault(module, fmt) == fmt, f"fixed frame format differs across ranks for {module}")
    require(frames.keys() == fixed.keys(), "fixed frame roster differs from schedule")
    require(schedule.fixed_wire == sum(frames.values()), "price schedule fixed wire differs")
    topology = None
    if "topology_sha256" in plan and (fixed or plan.get("fixed_members")):
        require("topology" in prices["inputs"], "fixed frames require pinned topology")
    if "topology" in prices["inputs"]:
        topology_ref = prices["inputs"]["topology"]
        topology = read_pin(Path(prices["input_directory"]), topology_ref)
        require(fixed == {m: fmt for m, fmt in topology["fixed_wire_manifest"].items() if fmt != "PASSTHROUGH"},
                "fixed frame formats differ from topology")
        require("topology_sha256" not in plan or topology_ref["sha256"] == plan["topology_sha256"],
                "price topology differs from plan")
        topology = topology | {"fixed_wire_manifest": fixed}
    degree = receipt.scope.tensor_parallel
    if fixed or degree > 1:
        manifests = {k: ref for k, ref in receipt.evidence.items() if k.startswith("manifest/")}
        require(manifests, "fixed frames require pinned producer manifest evidence")
        for name, ref in manifests.items():
            manifest = read_pin(receipt_dir, {"path": ref.path, "sha256": ref.sha256})
            mapped = deployed(plan, topology, manifest)[0] if plan and (topology is not None or degree > 1) else {}
            if degree > 1:
                arm = name.removeprefix("manifest/")
                export = receipt.evidence.get("export/" + arm)
                require(export, f"{name}: missing producer rank frames")
                producer = read_pin(receipt_dir, {"path": export.path, "sha256": export.sha256})
                require(producer["manifest_sha256"] == ref.sha256 and len(producer["rank_frames"]) == degree,
                        f"{name}: different producer rank manifest")
                for rank, modules in enumerate(producer["rank_frames"]):
                    require(modules.keys() == mapped.keys(), f"{name}: incomplete rank frames")
                    for module, wires in modules.items():
                        key = f"{mapped[module]['format']}/{module}"
                        size = sum(frame["bytes"] for frame in wires.values())
                        require(prices["rank_wire_bytes"].get(key, {}).get(str(rank)) == size,
                                f"{name}: captured rank bytes differ for {key}")
            for module, expected in fixed.items():
                source = mapped[module]["source_module"] if mapped else module
                info = manifest["modules"].get(source, {})
                size = info.get("container_bytes")
                require(type(size) is int and size == frames[module], f"{name}: manifest bytes differ for {module}")
                fmt = manifest_format(info)[0] if "family" in info else info.get("format")
                require(info.get("format", fmt) == fmt == expected, f"{name}: manifest format differs for {module}")
    return set(fixed.values()).union(fmt for menu in schedule.blocks for option in menu for fmt in option.assignment.values())


def _verified_variant_formats(prices, realized):
    allowed = prices.get("allowed_formats")
    requested = prices["inputs"].get("allowed_formats")
    if "platform_tier" in prices:
        from .pact_platform_tiers import allowed_formats_for_tier
        tier = prices["platform_tier"]
        require(prices["inputs"].get("platform_tier", tier) == tier, "price platform tier differs")
        requested = list(allowed_formats_for_tier(tier, sorted(realized) if requested is None else requested))
    require(allowed == requested, "allowed_formats differ from price inputs")
    if allowed is not None:
        require(isinstance(allowed, list) and all(isinstance(fmt, str) for fmt in allowed)
                and len(allowed) == len(realized) and set(allowed) == realized,
                "allowed_formats differ from realized wire formats")
    return allowed


def _stage3_inputs(priced, price_dir, receipt, combined, solve):
    inputs = priced["inputs"]
    root = Path(priced["input_directory"])
    require(all(inputs[k]["sha256"] == solve[k]["sha256"] for k in ("scope", "receipt"))
            and priced["schedule"]["sha256"] == solve["schedule"]["sha256"], "solve and price inputs differ")
    sources = dict(receipt=pin(root, inputs["receipt"]), schedule=pin(price_dir, priced["schedule"]),
                   scope=read_pin(root, inputs["scope"]))
    bound = ComminglingReceipt.parse(receipt, directory=sources["receipt"].path.parent, expected_scope=sources["scope"])
    schedule = PhysicalSchedule.read(sources["schedule"])
    require(bound.scope_digest == schedule.scope_digest == priced["scope_digest"], "price schedule scope differs")
    plan = read_pin(root, inputs["plan_inputs"]) if "plan_inputs" in inputs else {}
    if "plan_inputs" in inputs:
        require(bound.scope.profile_sha256 == inputs["plan_inputs"]["sha256"], "price plan differs from Stage 2")
    modeled_blocks = {}
    for menu in schedule.blocks:
        for option in menu:
            loss = sum(Fraction(combined[unit][fmt]["b2"]) for unit, fmt in option.assignment.items())
            require(loss == Fraction(option.loss), "schedule loss differs from pinned B2 prices")
            if option.time_source != "isolated":
                module = option.operators[0].module
                modeled_blocks.setdefault(module, []).append(option)
    if modeled_blocks:
        from .pact_v2_schedule_builder import ModelTopology
        topo = read_pin(root, inputs["topology"])
        blocks = {b.module: b for b in ModelTopology.from_json(topo).blocks}
        manifest = next(ref for key, ref in bound.evidence.items() if key.startswith("manifest/"))
        modules, _ = deployed(plan, topo, read_pin(sources["receipt"].path.parent,
                                                  {"path": manifest.path, "sha256": manifest.sha256}))
        catalog = read_pin(root, inputs["catalog"])["catalog"]
        degree = bound.scope.tensor_parallel
        if degree > 1:
            require_producer_catalog(bound, inputs["catalog"])
        for module, options in modeled_blocks.items():
            block, info = blocks[module], modules[module]
            require(list(block.members) == priced["members"][module], "priced member order differs from topology")
            _, cells, headers = wire_cells(module, info, block, (), catalog, combined, {}, {},
                                         directory=pin(root, inputs["catalog"]).path.parent, degree=degree)
            for option in options:
                key = frame_key(module, block.members, option.assignment)
                frame = priced["frames"][key]
                physical, local = modeled_frame(option, block.members, cells, headers, info["source_module"], degree)
                require(all(frame.get(k) == v for k, v in physical.items())
                        and priced["rank_wire_bytes"][key] == {str(i): n for i, n in enumerate(local)}
                        and frame.get("resident_by_rank") == list(option.resident_bytes)
                        and frame.get("reference_operators") == [u.operator for u in option.operators],
                        f"modeled price differs from scheduled evidence for {key}")
    accounting = source_model_accounting(plan) | dict(quantizable_params=priced["quantizable_params"],
                                                      plan_quantizable_params=plan.get("quantizable_params"))
    formats = _realized_wire_formats(priced, schedule, bound, plan, sources["receipt"].path.parent)
    return sources, accounting, formats, schedule.fixed_families


def _replay_campaign_frontier(root, case, solve, name, sources):
    raw = pinned_bytes(root, case["frontier"])
    frontier = campaign_json(raw)
    inputs = campaign_case_inputs(solve, solve["cases"][name], **sources)
    if inputs["backend"] == "rust":
        require_spark_host()
    replay_pareto_v2(frontier, raw, case["frontier"]["sha256"], point_id=None, **inputs)
    point_ids = [p["point_id"] for p in frontier["points"]]
    proofs = case["points"]
    require(len(point_ids) == len(proofs) and set(point_ids) == proofs.keys(), f"{name}: replay point roster differs")
    return frontier


def _replay_owner_index(receipt):
    owner_index = {}
    for key, op in receipt["scope"]["operators"].items():
        for module in op["modules"]:
            owner_index.setdefault((key.removeprefix(f"rank{op['rank']}/"), module), []).append((key, module))
    sizes = Counter()
    for row in receipt["resident_inventory"]:
        for owner in {(o["operator"], o["module"]) for o in row["owners"]}:
            sizes[owner] += row["byte_count"]
    return owner_index, sizes


def _replay_accounting(priced, receipt, owner_index, point, digest):
    owners_by_label, captured = owner_index
    owners = set(map(tuple, priced["stock"]))
    containers, projections = dict(priced["fixed_frames"]), {}
    degree = receipt["scope"]["tensor_parallel"]
    live = [0] * degree
    keys = []
    inventory = receipt["resident_inventory"]
    for module, members in priced["members"].items():
        key = frame_key(module, members, point["assignment"])
        keys.append(key)
        frame = priced["frames"][key]
        if "reference_operators" in frame:
            for rank, (anchor, size) in enumerate(zip(frame["reference_operators"], frame["resident_by_rank"], strict=True)):
                owner = anchor, module
                owners.add(owner)
                live[rank] += size - captured[owner]
        else:
            owners.update(owners_by_label[key, module])
        containers[module] = frame["container_bytes"]
        if frame["projections"]:
            projections[module] = frame["projections"]
    for row in inventory:
        if any((o["operator"], o["module"]) in owners for o in row["owners"]):
            live[row["rank"]] += row["byte_count"]
    wire = sum(containers.values())
    require(wire == point["wire_bytes"] and live == point["resident_by_rank"],
            f"wire or resident proof differs for {point['point_id']}")
    rank_wire = {}
    if degree > 1:
        for module in priced["fixed_frames"]:
            key, = {k.removeprefix(f"rank{receipt['scope']['operators'][k]['rank']}/") for k, m in owners if m == module}
            keys.append(key)
        rank_wire["wire_bytes_by_rank"] = [sum(priced["rank_wire_bytes"][k][str(rank)] for k in keys)
                                           for rank in range(degree)]
    return dict(**rank_wire, verdict="pass", point_id=point["point_id"], frontier_sha256=digest,
                solve_assignment_sha256=point["assignment_sha256"], replay_assignment_sha256=point["assignment_sha256"],
                wire_bytes=wire, resident_by_rank=live, manifest_wire_delta_bytes=0, census_resident_delta_bytes=[0] * len(live),
                container_bytes=containers, routed_container_bytes_by_projection=projections)


def _check_replay(root, proof, point, frontier, digest):
    require(pinned_bytes(root, proof["proposal"]) == replay_proposal_bytes(frontier, point, digest)
            and pinned_bytes(root, proof["assignment"]) == codec.encoded(point["assignment"]),
            f"replay proposal or assignment differs for {point['point_id']}")


def _case_policy(frontier):
    selection = frontier.get("latency_selection", {})
    return {key: frontier[key] for key in ("goal", "objective", "workload", "time_claim")} | dict(
        caps=frontier["caps"] | {"max_loss_rel": selection.get("max_loss_rel")},
        selection_rule=selection.get("rule"),
        **({"balanced_selection": {k: selection[k] for k in ("loss_weight", "latency_weight", "max_latency_rel")}}
           if selection.get("rule") == "balanced_workload_loss_v1" else {}))


def report_campaign(spec, base, output, *, spec_base=None, replay_recipe=None):
    priced = read_pin(base, spec["prices"])
    price_dir = pin(base, spec["prices"]).path.parent
    solved_raw = pinned_bytes(base, spec["solved"])
    solved = campaign_solve_json(solved_raw, stage="solved")
    solved_dir = pin(base, spec["solved"]).path.parent
    track = Path(campaign_label(spec["track"]))
    inputs = priced["inputs"]
    inputs_dir = Path(priced["input_directory"])
    history = spec.get("recorded_producer")
    if history:
        require(recorded_wave2c(replay_recipe) and replay_recipe["report"] ==
                {k: v for k, v in spec.items() if k not in ("prices", "solved")}, "unknown recorded report producer")
    receipt = exact_receipt_json(pinned_bytes(inputs_dir, inputs["receipt"]))
    combined = _read_b2(inputs_dir, inputs)
    solve = solved["inputs"]
    if not history:
        sources, accounting, realized, _ = _stage3_inputs(priced, price_dir, receipt, combined, solve)
        allowed = _verified_variant_formats(priced, realized)
        require(solve["cases"].keys() == solved["cases"].keys(), "solved case roster differs")
    receipt_dir = pin(inputs_dir, inputs["receipt"]).path.parent
    catalogue = read_pin(inputs_dir, inputs["catalog"])["catalog"]

    def publish(source_dir, record, name):
        return write(output, track / name, pinned_bytes(source_dir, record))

    schedule = publish(price_dir, priced["schedule"], "schedule.json")
    require(schedule["sha256"] == solved["inputs"]["schedule"]["sha256"]
            and inputs["receipt"]["sha256"] == solved["inputs"]["receipt"]["sha256"], "solve and price inputs differ")
    owner_index = _replay_owner_index(receipt)
    cases = {}
    fixed_wire = sum(priced["fixed_frames"].values())
    for name, case in solved["cases"].items():
        campaign_label(name)
        frontier = (read_pin(solved_dir, case["frontier"]) if history else
                    _replay_campaign_frontier(solved_dir, case, solve, name, sources))
        front = publish(solved_dir, case["frontier"], Path(name) / "frontier.json")
        require(frontier["schedule_sha256"] == schedule["sha256"] and frontier["scope_digest"] == priced["scope_digest"]
                and frontier["receipt_sha256"] == inputs["receipt"]["sha256"],
                f"{name}: different solve scope")
        points = {}
        curve = []
        for point in frontier["points"]:
            point_id = campaign_label(point["point_id"])
            sub = Path(name) / point_id
            replay = case["points"][point_id]
            if not history:
                _check_replay(solved_dir, replay, point, frontier, front["sha256"])
            assign = publish(solved_dir, replay["assignment"], sub / "assignment.json")
            proposal = publish(solved_dir, replay["proposal"], sub / "replay_proposal.json")
            mapping = point["assignment"]
            require(codec.sha256(mapping) == point["assignment_sha256"] == assign["sha256"], "replayed assignment differs")
            proof = dict(**_replay_accounting(priced, receipt, owner_index, point, front["sha256"]),
                assignment=assign, proposal=proposal, payload_bpp=8 * (point["wire_bytes"] - fixed_wire) / priced["quantizable_params"],
                cached_blob_sha256={u: role_digest([r["blob_sha256"] for r in wire_roles(catalog_record(catalogue, fmt, u))]) for u, fmt in mapping.items()},
                source_wire_sha256={u: combined[u][fmt]["wire_sha256"] for u, fmt in mapping.items()})
            live = proof["resident_by_rank"]
            if priced["shared_bf16_bytes"]:
                proof["shared_bf16_bytes"] = priced["shared_bf16_bytes"]
                proof["wire_bytes_including_shared_bf16"] = point["wire_bytes"] + priced["shared_bf16_bytes"]
            points[point_id] = write(output, track / sub / "replay.json", codec.encoded(proof))
            if not history:
                curve.append(_stage3_curve_point(point, frontier, accounting, fixed_wire))
        cases[name] = dict(status=frontier["status"], first_refusal=frontier["first_refusal"], frontier=front, points=points)
        if not history:
            cases[name].update(_case_policy(frontier) | {k: frontier[k] for k in ("complete", "loss_scale", "ticks_per_ms")})
            cases[name]["pareto_curve"] = _pareto_curve(curve, frontier["loss_scale"])

    provenance = inputs
    if history:
        # Keep the original producer references when replaying its file format.
        spec_base = spec_base or base
        provenance = {k: file_ref(spec_base / path) for k, path in history["files"].items()}
        for old, current in (("receipt", "receipt"), ("shared_catalog", "catalog"), ("runtime_contract", "runtime_contract")):
            require(provenance[old]["sha256"] == inputs[current]["sha256"], f"recorded {old} differs")
        recorded_cost = read_pin(base, provenance["b2"])
        require(recorded_cost["per_unit"] == combined, "combined B2 differs")
        historical_caps = read_pin(base, provenance["caps"])
        cases_used = solved["inputs"]["cases"]
        require(len(cases_used) == len(historical_caps) and all(
            cases_used[r["name"]]["caps"] == dict(wire=r["wire_bytes"], resident=[r["resident_bytes"]],
                                                  placement=None, latency_ms=r["latency_ms"])
            and cases_used[r["name"]]["workload"]["phases"] == [[receipt["scope"]["phases"][r["phase"]]["M"], 1]]
            for r in historical_caps), "recorded caps differ from solver inputs")
        require(read_pin(base, provenance["receipt_pin"])["sha256"] == inputs["receipt"]["sha256"],
                "recorded receipt pin differs")
        provenance["b2_components"] = {k: file_ref(pin(inputs_dir, ref).path) for k, ref in
            zip(history["b2_components"], inputs["sensitivity"], strict=True)}
        require(all(recorded_cost[k] == ref["sha256"] for k, ref in provenance["b2_components"].items()),
                "recorded B2 component identities differ")
        provenance["solver_sources"] = {k: file_ref(spec_base / path) for k, path in history["solver_sources"].items()}
        evidence = {k: file_ref(receipt_dir / ref["path"]) for k, ref in receipt["evidence"].items()}
        require(all(evidence[k]["sha256"] == ref["sha256"] for k, ref in receipt["evidence"].items()), "receipt evidence changed")
        provenance["receipt_evidence"] = evidence
        provenance["arm_inputs"] = {arm: [evidence[key], evidence["manifest/"+arm]] for key in evidence
                                    if key.startswith("census/") for arm in [key.removeprefix("census/")]}
    result = {k: priced[k] for k in ("quantizable_params", "uniform_endpoints", "cell_launch_agreement")}
    anchors = {}
    if not history:
        result.update(allowed_formats=allowed, **accounting)
        anchors["prices_sha256"] = spec["prices"]["sha256"]
        anchors["solved"] = write(output, "solved.json", solved_raw)
    write(output, "stage3_frontier_summary.json", codec.encoded(dict(schema=spec["summary_schema"], inputs=provenance,
        scope_digest=priced["scope_digest"], decode_once=priced["decode_once"], **anchors,
        tracks={str(track): dict(**result, cases=cases, schedule=schedule)})))


def _shared_catalog_pins(doc):
    inputs = doc["inputs"]
    return dict(scope_digest=doc["scope_digest"], sensitivity=sorted(r["sha256"] for r in inputs["sensitivity"]),
                **{k: inputs[k]["sha256"] for k in ("scope", "receipt", "catalog")})


def _point_latency_decomposition(point, frontier):
    """Price the published signed receipt components in workload ticks and milliseconds."""
    weights = [weight for _, weight in WorkloadSpec(**frontier["workload"]).active]
    breakdown = point["breakdown"]

    def weighted(ticks):
        return sum(weight * value for weight, value in zip(weights, ticks, strict=True))

    isolated = site = boundary = Fraction(0)
    for block in breakdown["blocks"]:
        isolated += weighted(block["isolated_ticks"])
        site += weighted(sum(sites.values()) for sites in block["site_ticks"])
    for edge in breakdown["edges"]:
        phase = edge["phase"]
        require(type(phase) is int and 0 <= phase < len(weights), "invalid boundary phase")
        boundary += weights[phase] * edge["ticks"]
    checkpoint = weighted(breakdown["checkpoint_ticks"])
    commingling = site + boundary + checkpoint
    require(isolated + commingling == point["workload_ticks"], "receipt components differ from workload ticks")
    ticks = dict(isolated=isolated, site=site, boundary=boundary, checkpoint=checkpoint, commingling=commingling)
    return {f"{k}_workload_ticks": v for k, v in ticks.items()} | {
        f"{k}_latency_ms": v / frontier["ticks_per_ms"] for k, v in ticks.items()}


def _matched_resident_budgets(source, target):
    def loss(point, case):
        return Fraction(point["loss_ticks"], case["loss_scale"])

    def latency(point, case):
        return Fraction(point["workload_ticks"], case["ticks_per_ms"])

    def order(point):
        return point["loss_ticks"], point["workload_ticks"], point["point_id"]

    targets = sorted(target["pareto_curve"], key=order)
    rank_count = len(targets[0]["resident_by_rank"])
    require(all(len(p["resident_by_rank"]) == rank_count for p in source["pareto_curve"] + targets),
            "resident rank counts differ")
    rows = []
    for point in source["pareto_curve"]:
        budget = point["resident_by_rank"]
        match = next((p for p in targets if all(n <= cap for n, cap in zip(p["resident_by_rank"], budget))), None)
        rows.append(dict(point_id=point["point_id"], resident_budget_bytes=sum(budget), resident_budget_by_rank=budget,
                         matched_point_id=match["point_id"] if match is not None else None,
                         delta_surrogate_loss=str(loss(match, target) - loss(point, source)) if match is not None else None,
                         delta_workload_latency_ms=str(latency(match, target) - latency(point, source)) if match is not None else None))
    return rows


def _matched_tier_budgets(source, target, case):
    src, dst = source["cases"][case], target["cases"][case]
    rows = _matched_resident_budgets(src, dst)
    source_count, target_count = source["family_count"], target["family_count"]
    for row in rows:
        before = src["latency_decomposition"][row["point_id"]]
        after = dst["latency_decomposition"][row["matched_point_id"]] if row["matched_point_id"] else None
        row.update(source_family_count=source_count, target_family_count=target_count,
                   tier_transition=f"{source_count}-family->{target_count}-family",
                   source_commingling_latency_ms=before["commingling_latency_ms"],
                   target_commingling_latency_ms=after["commingling_latency_ms"] if after else None,
                   **{f"delta_{k}": str(Fraction(after[k]) - Fraction(value)) if after else None
                      for k, value in before.items() if k.endswith("_latency_ms")})
    return rows


def compare_variant_frontiers(variant_reports, base, *, tier_by_variant=None):
    """Read pinned Stage 3 reports and return curves and exact target-minus-source deltas."""
    require(len(variant_reports) >= 2, "comparison requires at least two variants")
    shared = cases_by_name = None
    overrides = {} if tier_by_variant is None else tier_by_variant
    require(isinstance(overrides, Mapping) and all(isinstance(k, str) and isinstance(v, str) for k, v in overrides.items()),
            "tier_by_variant must be a mapping of strings")
    require(not (overrides.keys() - variant_reports.keys()), "tier mapping names an unknown variant")
    variants = {}
    for name, refs in sorted(variant_reports.items()):
        campaign_label(name)
        prices = read_pin(base, refs["prices"])
        report = read_pin(base, refs["summary"])
        provenance = _shared_catalog_pins(prices)
        require(report.get("prices_sha256") == refs["prices"]["sha256"] and _shared_catalog_pins(report) == provenance,
                f"{name}: report and prices provenance differ")
        require(shared is None or shared == provenance, f"{name}: Stage 0-2 provenance differs")
        shared = provenance
        inputs = prices["inputs"]
        require(report["inputs"] == inputs, f"{name}: report input references differ")
        root = Path(prices["input_directory"])
        price_dir = pin(base, refs["prices"]).path.parent
        summary_dir = pin(base, refs["summary"]).path.parent
        require("solved" in report, f"{name}: report requires a pinned solve summary")
        solve = campaign_solve_json(pinned_bytes(summary_dir, report["solved"]), stage="solved")["inputs"]
        receipt = exact_receipt_json(pinned_bytes(root, inputs["receipt"]))
        sources, accounting, realized, fixed_families = _stage3_inputs(prices, price_dir, receipt, _read_b2(root, inputs), solve)
        owner_index = _replay_owner_index(receipt)
        pinned_bytes(root, inputs["catalog"])
        track, = report["tracks"].values()
        require(track["cases"].keys() == solve["cases"].keys(), f"{name}: reported case roster differs")
        allowed = _verified_variant_formats(prices, realized)
        require(track["allowed_formats"] == allowed, f"{name}: allowed_formats differ")
        require(track["schedule"]["sha256"] == prices["schedule"]["sha256"], f"{name}: report schedule differs")
        pinned_bytes(summary_dir, track["schedule"])
        families = {format_family(fmt) for fmt in realized}
        tier = platform_tier(overrides[name]) if name in overrides else PLATFORM_TIERS.get(name.lower())
        if prices.get("platform_tier"):
            target = platform_tier(prices["platform_tier"])
            require(tier is None or target == tier, f"{name}: conflicting tier")
            tier = target
        if tier:
            require(name.lower() not in PLATFORM_TIERS or tier.name == name.lower(), f"{name}: conflicting tier")
            require(families.union(map(format_family, fixed_families)) <= tier.allowed_families,
                    f"{name}: formats outside {tier.name} tier")
        cases = {}
        contracts = {}
        fixed_wire = sum(prices["fixed_frames"].values())
        for case_name, case in track["cases"].items():
            label = f"{name}/{case_name}"
            frontier = _replay_campaign_frontier(summary_dir, case, solve, case_name, sources)
            require(frontier["goal"] == "frontier" and frontier["complete"] and frontier["status"] == "complete"
                    and frontier["points"], f"{label}: requires a complete, nonempty frontier")
            for point in frontier["points"]:
                proof = read_pin(summary_dir, case["points"][point["point_id"]])
                digest = case["frontier"]["sha256"]
                expected = _replay_accounting(prices, receipt, owner_index, point, digest)
                require(codec.encoded({k: proof.get(k) for k in expected}) == codec.encoded(expected),
                        f"{label}: replay proof differs for {point['point_id']}")
                _check_replay(summary_dir, proof, point, frontier, digest)
            policy = _case_policy(frontier)
            require(all(case.get(k) == v for k, v in policy.items()), f"{label}: report solve policy differs")
            contracts[case_name] = policy
            curve = [_stage3_curve_point(point, frontier, accounting, fixed_wire) for point in frontier["points"]]
            cases[case_name] = dict(**policy, loss_scale=frontier["loss_scale"], ticks_per_ms=frontier["ticks_per_ms"],
                                    pareto_curve=_pareto_curve(curve, frontier["loss_scale"]),
                                    latency_decomposition={p["point_id"]: {k: str(v) for k, v in
                                        _point_latency_decomposition(p, frontier).items()} for p in frontier["points"]})
        require(contracts and (cases_by_name is None or cases_by_name == contracts), f"{name}: solve cases differ")
        cases_by_name = contracts
        variants[name] = dict(prices_sha256=refs["prices"]["sha256"], summary_sha256=refs["summary"]["sha256"],
                              allowed_formats=allowed, family_count=len(families), tier=tier.name if tier else None, cases=cases)
    budgets = {source: {target: {case: _matched_tier_budgets(src, dst, case) for case in dst["cases"]}
                        for target, dst in variants.items() if target != source}
               for source, src in variants.items()}
    return dict(schema="prismaquant.pact_campaign.variant_frontier_comparison.v1", stage0_2=shared,
                variants=variants, matched_resident_budgets=budgets)


def format_mixing_tier_breakdown(variant_reports, base, *, tier_by_variant=None):
    """Return exact mixing costs for each ordered pair, case, and resident budget."""
    return compare_variant_frontiers(variant_reports, base, tier_by_variant=tier_by_variant)["matched_resident_budgets"]
