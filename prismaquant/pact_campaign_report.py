"""Write the campaign frontier with per-point wire and resident proofs."""
from fractions import Fraction
from pathlib import Path

from .contract_checks import Contract
from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from .pact_campaign_io import (
    campaign_label, catalog_record, pin, read_pin, require, role_digest, source_model_accounting, wire_roles, write,
)
from .pact_v2_promotion import frontier_observations, whole_model_bpp


def file_ref(path):
    return dict(path=str(path.resolve()), byte_count=path.stat().st_size, sha256=file_sha256hex(path))


def _curve_order(row, size):
    return row[size], row["loss_ticks"], row["workload_ticks"], row["point_id"]


def _pareto_curve(rows, loss_scale):
    wire = "wire_bytes"
    resident = "total_resident_bytes"
    for basis, size in (("wire", wire), ("resident", resident)):
        previous = None
        for row in sorted(rows, key=lambda r: _curve_order(r, size)):
            delta = row[size] - previous[size] if previous is not None else 0
            row.setdefault("marginal_loss_per_gb", {})[basis] = (
                (previous["loss_ticks"] - row["loss_ticks"]) * 10**9 / (delta * loss_scale) if delta else None)
            previous = row
    return sorted(rows, key=lambda row: _curve_order(row, resident))


def _stage3_curve_point(point, proof, frontier, accounting):
    fixed = accounting["fixed_source_bytes_total"]
    wire = proof["wire_bytes"]
    resident = sum(proof["resident_by_rank"])
    counts = dict(total_unique_params=accounting["total_unique_params"],
                  total_disk_bytes=None if fixed is None else wire + fixed, total_resident_bytes=resident)
    frontier_observations({k: v for k, v in counts.items() if v is not None}
                          | {"wire_bytes": wire, "quantizable_params": accounting["quantizable_params"]},
                          resident_by_rank=proof["resident_by_rank"])
    return dict(point_id=point["point_id"], wire_bytes=wire, wire_gb=wire / 10**9, resident_gb=resident / 10**9,
                disk_gb=None if counts["total_disk_bytes"] is None else counts["total_disk_bytes"] / 10**9,
                resident_by_rank=proof["resident_by_rank"], payload_bpp=proof["payload_bpp"],
                loss_ticks=point["loss"], surrogate_loss=point["loss"] / frontier["loss_scale"],
                workload_ticks=point["workload_ticks"], workload_latency_ms=point["workload_ticks"] / frontier["ticks_per_ms"],
                **counts, **whole_model_bpp(counts))


def report_campaign(spec, base, output, *, spec_base=None):
    priced = read_pin(base, spec["prices"])
    price_dir = pin(base, spec["prices"]).path.parent
    solved = read_pin(base, spec["solved"])
    solved_dir = pin(base, spec["solved"]).path.parent
    track = Path(campaign_label(spec["track"]))
    inputs = priced["inputs"]
    inputs_dir = Path(priced["input_directory"])
    history = spec.get("recorded_producer")
    if not history:
        plan = read_pin(inputs_dir, inputs["plan_inputs"]) if "plan_inputs" in inputs else {}
        accounting = source_model_accounting(plan) | {"quantizable_params": priced["quantizable_params"]}
    receipt = read_pin(inputs_dir, inputs["receipt"])
    receipt_dir = pin(inputs_dir, inputs["receipt"]).path.parent
    catalogue = read_pin(inputs_dir, inputs["catalog"])["catalog"]
    combined = {}
    for component in inputs["sensitivity"]:
        for unit, row in read_pin(inputs_dir, component)["per_unit"].items():
            combined.setdefault(unit, {}).update(row)
    def publish(source_dir, record, name):
        source = pin(source_dir, record)
        result = write(output, track / name, source.path.read_bytes())
        require(result["sha256"] == source.sha256, f"changed input {source.path}")
        return result

    schedule = publish(price_dir, priced["schedule"], "schedule.json")
    require(schedule["sha256"] == solved["inputs"]["schedule"]["sha256"]
            and inputs["receipt"]["sha256"] == solved["inputs"]["receipt"]["sha256"], "solve and price inputs differ")
    owner_index = {}
    for key, op in receipt["scope"]["operators"].items():
        for module in op["modules"]:
            owner_index.setdefault((key.removeprefix(f"rank{op['rank']}/"), module), []).append((key, module))
    cases = {}
    for name, case in solved["cases"].items():
        campaign_label(name)
        frontier = read_pin(solved_dir, case["frontier"])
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
                payload_bpp=8 * (point["wire_bytes"] - sum(priced["fixed_frames"].values())) / priced["quantizable_params"], manifest_wire_delta_bytes=0,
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
                curve.append(_stage3_curve_point(point, proof, frontier, accounting))
        cases[name] = dict(status=frontier["status"], first_refusal=frontier["first_refusal"], frontier=front, points=points)
        if not history:
            cases[name].update({k: frontier[k] for k in ("goal", "complete", "objective", "workload", "caps", "time_claim",
                                                       "loss_scale", "ticks_per_ms")})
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
    check = Contract()
    sensitivity = sorted({check.sha256(r["sha256"], where="sensitivity") for r in inputs["sensitivity"]})
    require(sensitivity, "missing sensitivity pins")
    return dict(scope_digest=check.sha256(doc["scope_digest"], where="scope_digest"), sensitivity=sensitivity,
                **{k: check.sha256(inputs[k]["sha256"], where=k) for k in ("receipt", "catalog")})


def _matched_resident_budgets(source, target):
    def loss(point, case):
        return Fraction(point["loss_ticks"], case["loss_scale"])

    def latency(point, case):
        return Fraction(point["workload_ticks"], case["ticks_per_ms"])

    incoming = iter(target["pareto_curve"])
    candidate = next(incoming, None)
    best = None
    rows = []
    for point in source["pareto_curve"]:
        budget = point["total_resident_bytes"]
        while candidate is not None and candidate["total_resident_bytes"] <= budget:
            rank = (candidate["loss_ticks"], candidate["workload_ticks"], candidate["point_id"])
            if best is None or rank < best[0]:
                best = rank, candidate
            candidate = next(incoming, None)
        match = best[1] if best is not None else None
        rows.append(dict(point_id=point["point_id"], resident_budget_bytes=budget,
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
        track, = report["tracks"].values()
        require(track["allowed_formats"] == prices.get("allowed_formats"), f"{name}: allowed_formats differ")
        cases = {}
        for case_name, case in track["cases"].items():
            require(case["goal"] == "frontier" and case["complete"], f"{name}/{case_name}: requires a complete frontier")
            cases[case_name] = {k: case[k] for k in ("objective", "workload", "caps", "time_claim", "loss_scale",
                                                    "ticks_per_ms", "pareto_curve")}
        contracts = {k: {f: case[f] for f in ("objective", "workload", "caps", "time_claim")} for k, case in cases.items()}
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
