"""Write the campaign frontier with per-point wire and resident proofs."""
from fractions import Fraction
from itertools import groupby
from pathlib import Path

from .commingling_receipt import ComminglingReceipt, exact_receipt_json
from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from .pact_campaign_io import (
    campaign_label, catalog_record, pin, pinned_bytes, read_pin, recorded_wave2c, require, role_digest,
    source_model_accounting, wire_roles, write,
)
from .pact_v2_binder import SCHEMA, PhysicalSchedule, verify_frontier_points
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
    reason = None
    try:
        frontier_observations({k: v for k, v in counts.items() if v is not None}
                              | {"wire_bytes": wire, "quantizable_params": quantizable}, resident_by_rank=ranks)
    except ValueError:
        reason = "inconsistent_model_accounting"
    if reason is None and counts["unquantizable_unique_params"] is None and counts["total_unique_params"] is not None:
        reason = "missing_unquantizable_unique_params"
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


def _stage3_inputs(priced, price_dir, receipt_raw, combined):
    inputs = priced["inputs"]
    root = Path(priced["input_directory"])
    receipt = ComminglingReceipt.parse(exact_receipt_json(receipt_raw),
        directory=pin(root, inputs["receipt"]).path.parent, expected_scope=read_pin(root, inputs["scope"]))
    schedule = PhysicalSchedule.read(pin(price_dir, priced["schedule"]))
    require(receipt.scope_digest == schedule.scope_digest == priced["scope_digest"], "price schedule scope differs")
    require(schedule.fixed_wire == sum(priced["fixed_frames"].values()), "price schedule fixed wire differs")
    for menu in schedule.blocks:
        for option in menu:
            loss = sum(Fraction(combined[unit][fmt]["b2"]) for unit, fmt in option.assignment.items())
            require(loss == Fraction(option.loss), "schedule loss differs from pinned B2 prices")
    plan = read_pin(root, inputs["plan_inputs"]) if "plan_inputs" in inputs else {}
    if "plan_inputs" in inputs:
        require(receipt.scope.profile_sha256 == inputs["plan_inputs"]["sha256"], "price plan differs from Stage 2")
    accounting = source_model_accounting(plan) | {"quantizable_params": priced["quantizable_params"]}
    return receipt, schedule, accounting


def _verify_campaign_frontier(priced, frontier, proofs, receipt, schedule, label):
    require(frontier["schema"] == SCHEMA and frontier["schedule_sha256"] == priced["schedule"]["sha256"]
            and frontier["scope_digest"] == priced["scope_digest"]
            and frontier["receipt_sha256"] == priced["inputs"]["receipt"]["sha256"], f"{label}: different solve scope")
    point_ids = [p["point_id"] for p in frontier["points"]]
    require(len(point_ids) == len(proofs) and set(point_ids) == proofs.keys(), f"{label}: replay point roster differs")
    verify_frontier_points(frontier, receipt, schedule)


def _check_replay(root, proof, point, frontier, digest):
    require(pinned_bytes(root, proof["proposal"]) == replay_proposal_bytes(frontier, point, digest)
            and pinned_bytes(root, proof["assignment"]) == codec.encoded(point["assignment"]),
            f"replay proposal or assignment differs for {point['point_id']}")


def _case_policy(frontier):
    selection = frontier.get("latency_selection", {})
    return {key: frontier[key] for key in ("goal", "objective", "workload", "time_claim")} | dict(
        caps=frontier["caps"] | {"max_loss_rel": selection.get("max_loss_rel")},
        selection_rule=selection.get("rule"))


def report_campaign(spec, base, output, *, spec_base=None, replay_recipe=None):
    priced = read_pin(base, spec["prices"])
    price_dir = pin(base, spec["prices"]).path.parent
    solved = read_pin(base, spec["solved"])
    solved_dir = pin(base, spec["solved"]).path.parent
    track = Path(campaign_label(spec["track"]))
    inputs = priced["inputs"]
    inputs_dir = Path(priced["input_directory"])
    history = spec.get("recorded_producer")
    if history:
        require(recorded_wave2c(replay_recipe) and replay_recipe["report"] ==
                {k: v for k, v in spec.items() if k not in ("prices", "solved")}, "unknown recorded report producer")
    receipt_raw = pinned_bytes(inputs_dir, inputs["receipt"])
    receipt = exact_receipt_json(receipt_raw)
    combined = _read_b2(inputs_dir, inputs)
    if not history:
        bound_receipt, physical, accounting = _stage3_inputs(priced, price_dir, receipt_raw, combined)
        require(inputs["scope"]["sha256"] == solved["inputs"]["scope"]["sha256"], "solve and price scopes differ")
    receipt_dir = pin(inputs_dir, inputs["receipt"]).path.parent
    catalogue = read_pin(inputs_dir, inputs["catalog"])["catalog"]

    def publish(source_dir, record, name):
        return write(output, track / name, pinned_bytes(source_dir, record))

    schedule = publish(price_dir, priced["schedule"], "schedule.json")
    require(schedule["sha256"] == solved["inputs"]["schedule"]["sha256"]
            and inputs["receipt"]["sha256"] == solved["inputs"]["receipt"]["sha256"], "solve and price inputs differ")
    owner_index = {}
    for key, op in receipt["scope"]["operators"].items():
        for module in op["modules"]:
            owner_index.setdefault((key.removeprefix(f"rank{op['rank']}/"), module), []).append((key, module))
    cases = {}
    fixed_wire = sum(priced["fixed_frames"].values())
    for name, case in solved["cases"].items():
        campaign_label(name)
        frontier = read_pin(solved_dir, case["frontier"])
        if not history:
            _verify_campaign_frontier(priced, frontier, case["points"], bound_receipt, physical, name)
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
            owners = set(map(tuple, priced["stock"]))
            containers, projections = dict(priced["fixed_frames"]), {}
            for module, members in priced["members"].items():
                fmt, = {mapping[u] for u in members}
                key = f"{fmt}/{module}"
                owners.update(owner_index[key, module])
                frame = priced["frames"][key]
                containers[module] = frame["container_bytes"]
                if frame["projections"]:
                    projections[module] = frame["projections"]
            live = [0] * receipt["scope"]["tensor_parallel"]
            for row in receipt["resident_inventory"]:
                if any((o["operator"], o["module"]) in owners for o in row["owners"]):
                    live[row["rank"]] += row["byte_count"]
            require(sum(containers.values()) == point["wire_bytes"] and live == point["resident_by_rank"],
                    f"{name}: wire or resident proof differs")
            proof = dict(verdict="pass", point_id=point_id, frontier_sha256=front["sha256"],
                solve_assignment_sha256=point["assignment_sha256"], replay_assignment_sha256=assign["sha256"],
                assignment=assign, proposal=proposal, wire_bytes=point["wire_bytes"],
                payload_bpp=8 * (point["wire_bytes"] - fixed_wire) / priced["quantizable_params"], manifest_wire_delta_bytes=0,
                census_resident_delta_bytes=[0] * len(live), resident_by_rank=live, container_bytes=containers,
                routed_container_bytes_by_projection=projections,
                cached_blob_sha256={u: role_digest([r["blob_sha256"] for r in wire_roles(catalog_record(catalogue, fmt, u))]) for u, fmt in mapping.items()},
                source_wire_sha256={u: combined[u][fmt]["wire_sha256"] for u, fmt in mapping.items()})
            if len(live) > 1:
                frame_tags = {m: mapping[members[0]] for m,members in priced["members"].items()}
                frame_tags.update({m: k.removeprefix(f"rank{receipt['scope']['operators'][k]['rank']}/").removesuffix("/" + m)
                                   for k, m in priced["stock"] if m in priced["fixed_frames"]})
                proof["wire_bytes_by_rank"] = [sum(priced["rank_wire_bytes"][f"{fmt}/{m}"][str(rank)] for m,fmt in frame_tags.items())
                                               for rank in range(len(live))]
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
        result.update(allowed_formats=priced.get("allowed_formats"), **accounting)
        anchors["prices_sha256"] = spec["prices"]["sha256"]
    write(output, "stage3_frontier_summary.json", codec.encoded(dict(schema=spec["summary_schema"], inputs=provenance,
        scope_digest=priced["scope_digest"], decode_once=priced["decode_once"], **anchors,
        tracks={str(track): dict(**result, cases=cases, schedule=schedule)})))


def _shared_catalog_pins(doc):
    inputs = doc["inputs"]
    return dict(scope_digest=doc["scope_digest"], sensitivity=sorted(r["sha256"] for r in inputs["sensitivity"]),
                **{k: inputs[k]["sha256"] for k in ("scope", "receipt", "catalog")})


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


def compare_variant_frontiers(variant_reports, base):
    """Read pinned Stage 3 reports and return curves and exact target-minus-source deltas."""
    require(len(variant_reports) >= 2, "comparison requires at least two variants")
    shared = cases_by_name = None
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
        receipt, schedule, accounting = _stage3_inputs(
            prices, price_dir, pinned_bytes(root, inputs["receipt"]), _read_b2(root, inputs))
        pinned_bytes(root, inputs["catalog"])
        track, = report["tracks"].values()
        require(track["allowed_formats"] == prices.get("allowed_formats"), f"{name}: allowed_formats differ")
        require(track["schedule"]["sha256"] == prices["schedule"]["sha256"], f"{name}: report schedule differs")
        pinned_bytes(summary_dir, track["schedule"])
        cases = {}
        contracts = {}
        fixed_wire = sum(prices["fixed_frames"].values())
        for case_name, case in track["cases"].items():
            label = f"{name}/{case_name}"
            frontier = read_pin(summary_dir, case["frontier"])
            require(frontier["goal"] == "frontier" and frontier["complete"] and frontier["status"] == "complete"
                    and frontier["points"], f"{label}: requires a complete, nonempty frontier")
            _verify_campaign_frontier(prices, frontier, case["points"], receipt, schedule, label)
            for point in frontier["points"]:
                proof = read_pin(summary_dir, case["points"][point["point_id"]])
                _check_replay(summary_dir, proof, point, frontier, case["frontier"]["sha256"])
            policy = _case_policy(frontier)
            require(all(case.get(k) == v for k, v in policy.items()), f"{label}: report solve policy differs")
            contracts[case_name] = policy
            curve = [_stage3_curve_point(point, frontier, accounting, fixed_wire) for point in frontier["points"]]
            cases[case_name] = dict(**policy, loss_scale=frontier["loss_scale"], ticks_per_ms=frontier["ticks_per_ms"],
                                    pareto_curve=_pareto_curve(curve, frontier["loss_scale"]))
        require(contracts and (cases_by_name is None or cases_by_name == contracts), f"{name}: solve cases differ")
        cases_by_name = contracts
        variants[name] = dict(prices_sha256=refs["prices"]["sha256"], summary_sha256=refs["summary"]["sha256"],
                              allowed_formats=track["allowed_formats"], cases=cases)
    budgets = {source: {target: {case: _matched_resident_budgets(variants[source]["cases"][case], data)
                                 for case, data in variants[target]["cases"].items()}
                        for target in variants if target != source}
               for source in variants}
    return dict(schema="prismaquant.pact_campaign.variant_frontier_comparison.v1", stage0_2=shared,
                variants=variants, matched_resident_budgets=budgets)
