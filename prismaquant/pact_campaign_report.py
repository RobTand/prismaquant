"""Write the campaign frontier with per-point wire and resident proofs."""
from pathlib import Path

from .pact_campaign_io import catalog_record, role_digest, wire_roles
from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from .pact_campaign_io import campaign_label, pin, read_pin, require, write


def file_ref(path):
    return dict(path=str(path.resolve()), byte_count=path.stat().st_size, sha256=file_sha256hex(path))


def report_campaign(spec, base, output, *, spec_base=None):
    priced = read_pin(base, spec["prices"])
    price_dir = pin(base, spec["prices"]).path.parent
    solved = read_pin(base, spec["solved"])
    solved_dir = pin(base, spec["solved"]).path.parent
    track = Path(campaign_label(spec["track"]))
    inputs = priced["inputs"]
    inputs_dir = Path(priced["input_directory"])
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
        require(frontier["schedule_sha256"] == schedule["sha256"] and frontier["scope_digest"] == priced["scope_digest"],
                f"{name}: different solve scope")
        points = {}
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
        cases[name] = dict(status=frontier["status"], first_refusal=frontier["first_refusal"], frontier=front, points=points)

    provenance = inputs
    if history := spec.get("recorded_producer"):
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
    write(output, "stage3_frontier_summary.json", codec.encoded(dict(schema=spec["summary_schema"], inputs=provenance,
        scope_digest=priced["scope_digest"], decode_once=priced["decode_once"],
        tracks={str(track): dict(**result, cases=cases, schedule=schedule)})))
