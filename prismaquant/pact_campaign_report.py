"""Write the campaign frontier with per-point wire and resident proofs."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from fractions import Fraction
from itertools import groupby
from math import lcm
from pathlib import Path

from .commingling_receipt import OperatorScope, exact_receipt_json
from .digests import DIRECT_ASCII_STRICT as codec, IncrementalSha256, file_sha256hex, is_sha256hex
from .io_engine import _digest_verify_workers, ordered_io_windows
from .pact_campaign_io import (
    Wave2CRecords, campaign_case_inputs, campaign_json, campaign_label, campaign_solve_json, catalog_roles, pin, pinned_bytes, read_pin, recorded_wave2c,
    recorded_trace_digests, require, role_digest, source_model_accounting, trace_digests, wire_health, write,
)
from .pact_campaign_mixed import require_producer_catalog, frame_key, modeled_frame, wire_cells
from .pact_campaign_plan import block_owners, deployed, manifest_format, require_merged_partition, require_tessera_plan, sidecar_formats
from .pact_campaign_ranks import campaign_rank_count, producer_fit, require_campaign_fit_ranks
from .pact_campaign_receipt import (
    _matches_prime, _phase_trials, combined_backings, compiled_decode_phase_names, ep_arm_evidence, slowest_rank_trials,
)
from .pact_campaign_roles import EMBEDDING_OWNERS, EDITIONS, OPTIONAL_HEADS, block_format_key, tier_admits, validate_role_formats
from .pact_checkpoint_files import catalog_stored_blobs, reconcile_wire_bytes, require_priced_alphabets, sidecar_price
from .pact_embedding import (
    HOST_BF16_FORMAT, RAW_EMBEDDING_FORMATS, embedding_menu, encoded_rank_bytes, host_pinned_record, is_mcw1_format,
    lookup_cost, module_carry_bytes,
)
from .pact_platform_tiers import PLATFORM_TIERS, allowed_formats_for_tier, format_family, platform_tier, resolve_unified_memory
from .pact_v2_binder import PhysicalSchedule, ReplayBindingCache, WorkloadSpec, replay_pareto_v2, verify_frontier_v2
from .pact_v2_cli import replay_proposal_bytes
from .pact_v2_promotion import frontier_observations, whole_model_bpp


def file_ref(path):
    return dict(path=str(path.resolve()), byte_count=path.stat().st_size, sha256=file_sha256hex(path))


def _curve_order(row, size):
    return row[size], row["loss_ticks"], row["workload_ticks"], row["point_id"]


def _pareto_curve(rows, loss_scale):
    resident = "max_resident_bytes" if rows and "max_resident_bytes" in rows[0] else "total_resident_bytes"
    for basis, size in (("wire", "wire_bytes"), ("resident", resident)):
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


def assignment_sidecar(priced, assignment):
    refs = priced.get("alphabet_refs", {})
    if not refs:
        return {}
    members = priced["members"]
    labels = [key for key in refs if key.split("/", 1)[1] not in members]
    labels.extend(frame_key(name, units, assignment) for name, units in members.items())
    return sidecar_price(priced, labels)


def _stage3_curve_point(point, frontier, accounting, fixed_wire, priced=None):
    fixed = accounting["fixed_source_bytes_total"]
    wire = point["wire_bytes"]
    shared = assignment_sidecar(priced, point["assignment"]) if priced else {}
    ranks = point["resident_by_rank"]
    resident = sum(ranks)
    counts = dict(total_unique_params=accounting["total_unique_params"],
                  unquantizable_unique_params=accounting["unquantizable_unique_params"],
                  total_disk_bytes=None if fixed is None else wire + fixed + accounting.get("sidecar_bytes", 0)
                  + shared.get("shared_alphabet_bytes", 0),
                  total_resident_bytes=resident)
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
    if "parallelism" in accounting:
        counts["max_resident_bytes"] = max(ranks)
    host = [priced["frames"][f"{fmt}/{unit}"]["lookup_host_resident"] for unit, fmt in point["assignment"].items()
            if fmt == HOST_BF16_FORMAT] if priced else []
    if host:  # The host lookup's pinned RAM, beside the CUDA bytes that it frees.
        counts.update(embed_host_bytes_by_rank=host[0], embed_host_bytes=sum(host[0]))
    return dict(point_id=point["point_id"], wire_bytes=wire, wire_gb=wire / 10**9, resident_gb=resident / 10**9,
                disk_gb=None if counts["total_disk_bytes"] is None else counts["total_disk_bytes"] / 10**9,
                resident_by_rank=ranks, payload_bpp=8 * (wire - fixed_wire) / quantizable,
                loss_ticks=point["loss"], surrogate_loss=point["loss"] / frontier["loss_scale"],
                workload_ticks=point["workload_ticks"], workload_latency_ms=point["workload_ticks"] / frontier["ticks_per_ms"],
                **counts, **bpp, **shared)


def _replay_sources(priced, price_dir, schedule_raw=None):
    root, inputs = Path(priced["input_directory"]), priced["inputs"]
    pins = dict(receipt=pin(root, inputs["receipt"]), schedule=pin(price_dir, priced["schedule"]),
                scope=pin(root, inputs["scope"]))
    return dict(**pins, replay_cache=ReplayBindingCache(**pins, schedule_raw=schedule_raw))


def _report_inputs(priced, sources):
    inputs, root = priced["inputs"], Path(priced["input_directory"])
    receipt = sources["replay_cache"].document if sources else exact_receipt_json(pinned_bytes(root, inputs["receipt"]))
    traces = trace_digests(receipt["evidence"])

    def stage1(ref):
        doc = read_pin(root, ref)
        pins, recorded = trace_digests(doc), recorded_trace_digests(doc)
        require((pins or recorded) == traces == (recorded or pins), "Stage 1 traces differ from Stage 2")
        return doc

    combined = {}
    for component in inputs["sensitivity"]:
        for unit, row in stage1(component)["per_unit"].items():
            prices = combined.setdefault(unit, {})
            require(not prices.keys() & row.keys(), f"duplicate B2 prices for {unit}")
            prices.update(row)
    require(combined, "missing B2 prices")
    return receipt, combined, stage1(inputs["catalog"])


def _verify_ep_receipt(plan, receipt, root):
    """Replay the sealed worker evidence before using its resident or timing prices."""
    from statistics import mean

    from .pact_stage2_affine import read_ahead

    scope, evidence = receipt["scope"], receipt["evidence"]
    degree = campaign_rank_count(plan)
    require(scope["tensor_parallel"] == degree and scope["rank_ownership"] == [f"rank{r}" for r in range(degree)]
            and evidence.get("protocol", {}).get("sha256") == scope["protocol_sha256"], "different EP scope")

    def load(key):
        return read_pin(root, evidence[key])

    def read(key, ref=None, load=load):
        pin = evidence.get(key)
        require(pin and (ref is None or ref["sha256"] == pin["sha256"]), f"missing or different EP evidence for {key}")
        return load(key)

    protocol = read("protocol")
    arms = protocol["arms"]
    require(arms and set(arms) == {k.split("/", 1)[1] for k in evidence if k.startswith("manifest/")},
            "different EP arm roster")
    compiled = compiled_decode_phase_names(scope.get("graph_mode", "none"), scope["phases"])
    censuses, summaries, isolated = defaultdict(list), {}, {}
    pin_keys = [[f"{kind}/{arm}" for kind in ("manifest", "export")]
                + [f"{kind}/{arm}/rank-{r}" for r in range(degree) for kind in ("census", "trials")] for arm in arms]
    with read_ahead(load, pin_keys) as takes:
        for (arm, refs), keys, take in zip(arms.items(), pin_keys, takes):
            ahead = lambda key: take(keys.index(key))
            manifest = read("manifest/" + arm, refs["manifest"], ahead)
            producer = read("export/" + arm, refs["export_binding"], ahead)
            require(producer["manifest_sha256"] == refs["manifest"]["sha256"]
                    and producer["plan_inputs_sha256"] == scope["profile_sha256"]
                    and len(refs["census"]) == len(refs["trials"]) == degree, "different EP producer or rank roster")
            trials, rows = [], []
            for r in range(degree):
                suffix = f"{arm}/rank-{r}"
                census = read("census/" + suffix, refs["census"][r], ahead)
                trial = read("trials/" + suffix, refs["trials"][r], ahead)
                require(census["arm"] == arm and census["checkpoint_manifest_sha256"] == refs["manifest"]["sha256"]
                        and census["export_binding_sha256"] == refs["export_binding"]["sha256"]
                        and census["measurement"]["plan_inputs_sha256"] == scope["profile_sha256"]
                        and census["measurement"]["source_files_sha256"] == producer["source_files_sha256"]
                        and census["graph_mode"] == scope.get("graph_mode", "none")
                        and _matches_prime(census["isolated_stream_prime_cycles"], trial)
                        and trial["census_sha256"] == refs["census"][r]["sha256"]
                        and codec.encoded(trial["measurement"]) == codec.encoded(census["measurement"]),
                        "different EP census or trial")
                rows.append(census)
                censuses[r].append(census)
                trials.append(trial["rows"])
            draws = slowest_rank_trials(trials, compiled_decode_phases=compiled)
            summaries[arm] = ep_arm_evidence(plan, rows, producer, manifest, draws)
            isolated[arm] = {}
            for phase in scope["phases"]:
                samples = _phase_trials(draws, phase, rows[0]["measurement"]["reps"])
                isolated[arm][phase] = {m: mean(d[side]["isolated"][m] for d in samples for side in ("A", "B"))
                                        for m in samples[0]["order"]}
    parallel = dict(tp_size=plan["tensor_parallel"], ep_size=plan["expert_parallel"], world_size=degree, arms=summaries)
    require(codec.encoded(parallel) == codec.encoded(protocol.get("parallelism"))
            and codec.encoded(isolated) == codec.encoded(read("synchronous_isolated")), "different EP admission evidence")
    backings, operators = [], {}
    for r in range(degree):
        ops, inventory = combined_backings(censuses[r], scope["phases"], r)
        operators.update(ops)
        backings.extend(dict(row, evidence="resident_tensors") for row in inventory)
    require(codec.encoded(operators) == codec.encoded(scope["operators"])
            and codec.encoded(backings) == codec.encoded(receipt["resident_inventory"]), "different EP resident inventory")
    return parallel


def _receipt_degree(plan, scope):
    # Dense operator fixtures have no routed workers. Their EP field only describes the package.
    if (plan.get("expert_parallel", 1) > 1 and not plan.get("stacks")
            and scope.checkpoint_kind == "operator_fixture" and scope.structure == "dense"):
        return plan["tensor_parallel"]
    return campaign_rank_count(plan)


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
        require(len(set(op.coordinates)) == 1, f"ambiguous fixed frame format for {module}")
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
    if "tensor_parallel" in plan:
        require(_receipt_degree(plan, receipt.scope) == degree, "catalog tp_size or ep_size differs from the receipt")
        _catalog_parallelism(plan, topology or {})
    manifests = {k: ref for k, ref in receipt.evidence.items() if k.startswith("manifest/")}
    if fixed or degree > 1 or manifests:
        require(manifests, "fixed frames require pinned producer manifest evidence")
        for name, ref in manifests.items():
            manifest = read_pin(receipt_dir, {"path": ref.path, "sha256": ref.sha256})
            if "tensor_parallel" in plan and (fit := manifest.get("totals", {}).get("per_rank")) is not None:
                bound = receipt.evidence.get("export/" + name.removeprefix("manifest/"))
                binding = read_pin(receipt_dir, {"path": bound.path, "sha256": bound.sha256}) if bound else None
                _catalog_parallelism(plan, topology or {}, producer_fit(fit, plan, binding))
            shared = "shared_alphabets" in manifest
            check_alphabets = shared or prices.get("alphabet_refs")
            if not (fixed or degree > 1 or check_alphabets):
                continue
            require(plan or not check_alphabets, f"{name}: shared alphabets require a pinned plan")
            mapped = deployed(plan, topology, manifest, unified_memory=prices.get("unified_memory"))[0] if plan and (
                topology is not None or degree > 1 or check_alphabets) else {}
            arm = name.removeprefix("manifest/")
            if shared:
                for rank in range(degree):
                    key = f"census/{arm}" + (f"/rank-{rank}" if degree > 1 else "")
                    source = receipt.evidence[key]
                    census = read_pin(receipt_dir, dict(path=source.path, sha256=source.sha256))
                    reconcile_wire_bytes(manifest, census)
                    require_priced_alphabets(prices, mapped, manifest, refs=census["alphabet_refs"], digests=census["wire_digests"])
            elif check_alphabets:
                require_priced_alphabets(prices, mapped, manifest)
            if degree > 1:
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
                fmt = manifest_format(mapped.get(module, info))[0] if "family" in info else info.get("format")
                require(info.get("format", fmt) == fmt == expected, f"{name}: manifest format differs for {module}")
    return set(fixed.values()).union(fmt for menu in schedule.blocks for option in menu for fmt in option.assignment.values())


def _verified_variant_formats(prices, realized, escapes=None):
    allowed = prices.get("allowed_formats")
    requested = prices["inputs"].get("allowed_formats")
    if requested is not None and "adaptive" in (prices["inputs"].get("continuous") or {}):
        requested = [fmt for fmt in requested if fmt in realized]
    tier = prices.get("platform_tier")
    require(prices["inputs"].get("platform_tier", tier) == tier, "price platform tier differs")
    if tier is not None:
        requested = list(allowed_formats_for_tier(tier, sorted(realized) if requested is None else requested))
    require(allowed == requested, "allowed_formats differ from price inputs")
    if allowed is not None:
        escaped = {fmt for row in (escapes or {}).values() for fmt in row}
        require(isinstance(allowed, list) and all(isinstance(fmt, str) for fmt in allowed)
                and len(allowed) == len(set(allowed)) and realized <= set(allowed) <= realized | escaped,
                "allowed_formats differ from realized wire formats")
    return allowed


def _adaptive_topology(priced, price_dir, plan, bound, combined):
    """Rebuild the captured menu from sealed operators and the same Stage 1 draw."""
    from .pact_campaign_plan import refinement_domain
    inputs = priced["inputs"]
    root = Path(priced["input_directory"])
    topology = read_pin(root, inputs["topology"])
    doc = read_pin(price_dir, priced["continuous_proposals"])
    require(doc["schema"] == "prismaquant.pact_continuous_proposals.v1"
            and doc["scope_sha256"] == bound.scope_digest and doc["contract_sha256"] == bound.scope.contract_sha256
            and doc["plan_inputs_sha256"] == inputs["plan_inputs"]["sha256"]
            and doc["topology_sha256"] == plan["topology_sha256"] == inputs["topology"]["sha256"]
            and doc["serving_image"] == inputs["image"] and doc["realized_formats"] == priced["adaptive_formats"],
            "adaptive menu differs from the pinned campaign")
    previous = refinement_domain(inputs, root, topology, plan=plan, serving_image=inputs["image"])
    captured = defaultdict(set)
    for op in bound.scope.operators.values():
        if op.family != "stock" and len(set(op.coordinates)) == 1:
            for module in op.modules:
                captured[module].add(op.candidate(op.reference_rungs[0]))
    require(doc["realized_formats"].keys() == {b["module"] for b in topology["blocks"]},
            "adaptive block roster differs from topology")
    blocks = []
    for block in topology["blocks"]:
        name, units = block["module"], block["members"]
        formats = {fmt for fmt in captured[name] if all("b2" in combined[u].get(fmt, {})
                   and "wire_health" not in combined[u][fmt] for u in units)}
        if inputs.get("allowed_formats") is not None:
            formats.intersection_update(inputs["allowed_formats"])
        if tier := priced.get("platform_tier"):
            formats = set(allowed_formats_for_tier(tier, formats))
        require(sorted(formats) == doc["realized_formats"][name], f"adaptive capture menu differs at {name}")
        extra = formats - {fmt for _, fmt in block["candidate_formats"]}
        for unit in units:
            require(extra <= set(doc["qualified_formats"][unit]) and (not previous or extra <= set(previous[unit])),
                    f"unqualified refinement at {unit}")
        blocks.append(block | {"candidate_formats": [[f, f] for f in sorted(formats)]})
    return topology | {"blocks": blocks}


def _stage3_inputs(priced, price_dir, sources, combined, solve, catalog_doc=None):
    inputs = priced["inputs"]
    root = Path(priced["input_directory"])
    # A campaign joins its stages by real digests. Two null pins are not one input.
    require(all(is_sha256hex(a["sha256"]) and a["sha256"] == solve[k]["sha256"] for k, a in
                (("scope", inputs["scope"]), ("receipt", inputs["receipt"]), ("schedule", priced["schedule"]))),
            "solve and price inputs differ")
    cache = sources["replay_cache"]
    bound, schedule = cache.prices, cache.physical
    escaped = {u: {f: wire_health(row) for f, row in rows.items() if "wire_health" in row}
               for u, rows in combined.items() if any("wire_health" in row for row in rows.values())}
    require(schedule.wire_health_escapes == escaped, "schedule wire_health differs from Stage 1")
    require(cache.scope_digest == schedule.scope_digest == priced["scope_digest"], "price schedule scope differs")
    plan = read_pin(root, inputs["plan_inputs"]) if "plan_inputs" in inputs else {}
    if "plan_inputs" in inputs:
        require(bound.scope.profile_sha256 == inputs["plan_inputs"]["sha256"], "price plan differs from Stage 2")
    require(priced.get("platform_tier") == inputs.get("platform_tier", plan.get("platform_tier")),
            "price platform tier differs from the campaign")
    emb = plan.get("embedding", {})
    require(("formats" in emb) == (schedule.embedding is not None), "embedding block differs from plan")
    unified = resolve_unified_memory((plan, inputs), priced.get("platform_tier"))
    declared = any("unified_memory" in doc for doc in (plan, inputs))
    require(priced.get("unified_memory") == (unified if declared else None), "price memory topology differs from the campaign")
    if schedule.embedding is not None:
        from .pact_campaign_mixed import lookup_prices
        catalog = (catalog_doc if catalog_doc is not None else read_pin(root, inputs["catalog"]))["catalog"]
        lookup, _, options, frames = lookup_prices(emb, bound, combined, catalog, unified)
        allowed = priced.get("allowed_formats")
        menu = tuple(o for o in options if allowed is None or set(o.assignment.values()) <= set(allowed))
        require(priced.get("embed_host_bytes_by_rank") == lookup.get("host_resident_bytes_by_rank"),
                "price host lookup bytes differ from the schedule")
        require(schedule.embedding == lookup and schedule.blocks[-1] == menu
                and priced["members"].get(emb["owner"]) == [emb["owner"]]
                and all(priced["frames"].get(k) == v for k, v in frames.items()),
                "embedding schedule or frames differ from Stage 1")
    adaptive = "adaptive" in (inputs.get("continuous") or {})
    topo = _adaptive_topology(priced, price_dir, plan, bound, combined) if adaptive else None
    if adaptive:
        menus = {menu[0].operators[0].module: sorted({f for o in menu for f in o.assignment.values()})
                 for menu in schedule.blocks if menu[0].time_source != "embedding_lookup_v1"}
        require(len(menus) + int(schedule.embedding is not None) == len(schedule.blocks) and menus == priced["adaptive_formats"],
                "adaptive schedule differs from the measured menu")
    modeled_blocks = {}
    for menu in schedule.blocks:
        for option in menu:
            require(not escaped or all(f not in escaped.get(u, ()) for u, f in option.assignment.items()),
                    "schedule uses a cell that failed wire_health")
            gather = option.time_source == "embedding_lookup_v1"
            loss = sum(Fraction((lookup_cost(combined, emb, fmt) if gather else combined[unit][fmt])["b2"])
                       for unit, fmt in option.assignment.items())
            require(loss == Fraction(option.loss), "schedule loss differs from pinned B2 prices")
            if option.time_source not in ("isolated", "embedding_lookup_v1"):
                module = option.operators[0].module
                legacy = f"{block_format_key(option.assignment)}/{module}"
                key = frame_key(module, priced["members"][module], option.assignment)
                if key in priced["frames"] or legacy not in bound.scope.operators or legacy not in priced["frames"]:
                    modeled_blocks.setdefault(module, []).append(option)
    if modeled_blocks:
        from .pact_v2_schedule_builder import ModelTopology
        topo = topo or read_pin(root, inputs["topology"])
        blocks = {b.module: b for b in ModelTopology.from_json(topo).blocks}
        manifest = next(ref for key, ref in bound.evidence.items() if key.startswith("manifest/"))
        modules, _ = deployed(plan, topo, read_pin(sources["receipt"].path.parent,
                                                  {"path": manifest.path, "sha256": manifest.sha256}))
        catalog = (catalog_doc if catalog_doc is not None else read_pin(root, inputs["catalog"]))["catalog"]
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
    sidecars = sidecar_formats(plan)
    sizes = [priced["frames"].get(f"{fmt}/{name}", {}).get("container_bytes") for name, fmt in sidecars.items()]
    require(all(type(n) is int and n > 0 for n in sizes)
            and sidecars.keys().isdisjoint(priced["fixed_frames"].keys() | priced["members"].keys()),
            "missing or overlapping sidecar frame bytes")
    accounting = source_model_accounting(plan) | dict(quantizable_params=priced["quantizable_params"],
                                                      plan_quantizable_params=plan.get("quantizable_params"),
                                                      sidecar_bytes=sum(sizes))
    if plan.get("expert_parallel", 1) > 1 and _receipt_degree(plan, bound.scope) > plan["tensor_parallel"]:
        require(len(schedule.fixed_resident) == campaign_rank_count(plan), "catalog schedule rank count differs")
        accounting["parallelism"] = _verify_ep_receipt(plan, cache.document, sources["receipt"].path.parent)
    formats = _realized_wire_formats(priced, schedule, bound, plan, sources["receipt"].path.parent)
    return accounting, schedule, formats, plan


def _ordered_cases(names, verify):
    names = tuple(map(campaign_label, names))
    workers = min(len(names), _digest_verify_workers())
    if workers <= 1:
        return ((name, verify(name)) for name in names)
    return ordered_io_windows(names, lambda pool, name: pool.submit(verify, name).result, workers)


def _replay_campaign_frontier(root, case, solve, name, sources, check=None):
    raw = pinned_bytes(root, case["frontier"])
    frontier = campaign_json(raw)
    inputs = campaign_case_inputs(solve, solve["cases"][name], **sources)
    (check or replay_pareto_v2)(frontier, raw, case["frontier"]["sha256"], point_id=None, **inputs)
    point_ids = [p["point_id"] for p in frontier["points"]]
    proofs = case["points"]
    require(len(point_ids) == len(proofs) and set(point_ids) == proofs.keys(), f"{name}: replay point roster differs")
    return frontier


def _verify_report_case(root, case, solve, name, sources, priced, receipt, owner_index):
    frontier = _replay_campaign_frontier(root, case, solve, name, sources)
    for point in frontier["points"]:
        proof = read_pin(root, case["points"][point["point_id"]])
        digest = case["frontier"]["sha256"]
        expected = _replay_accounting(priced, receipt, owner_index, point, digest)
        require(codec.encoded({k: proof.get(k) for k in expected}) == codec.encoded(expected),
                f"{name}: replay proof differs for {point['point_id']}")
        _check_replay(root, proof, point, frontier, digest)
    policy = _case_policy(frontier)
    require(all(case.get(k) == v for k, v in policy.items()), f"{name}: report solve policy differs")
    return frontier, policy


def _replay_owner_index(receipt, schedule=None):
    owner_index = {}
    for key, op in receipt["scope"]["operators"].items():
        for module in op["modules"]:
            owner_index.setdefault((key.removeprefix(f"rank{op['rank']}/"), module), []).append((key, module))
    if schedule is not None:
        for menu in schedule.blocks:
            for option in menu:
                if len(set(option.assignment.values())) > 1:
                    tag = block_format_key(option.assignment)
                    modules = {use.module for use in option.operators}
                    require(len(modules) == 1, "mixed frame requires one physical module")
                    module, = modules
                    uses = {receipt["scope"]["operators"][use.operator]["rank"]: use for use in option.operators}
                    use = option.operators[0]
                    captured = owner_index.get((frame_key(module, use.members, option.assignment), module))
                    owners = owner_index.setdefault((f"{tag}/{module}", module),
                                                    captured or [(use.operator, module) for use in option.operators])
                    for key, _ in owners:
                        op = receipt["scope"]["operators"][key]
                        use = uses[op["rank"]]
                        if key != use.operator:
                            ref = receipt["scope"]["operators"][use.operator]
                            require(all(op[field] == ref[field] for field in (
                                "role_order", "role_rows", "columns", "structure", "family"))
                                and list(OperatorScope.parse(op).formats) == [option.assignment[m] for m in use.members],
                                "mixed frame has conflicting census owners")
                    require({receipt["scope"]["operators"][key]["rank"] for key, _ in owners} == uses.keys(),
                            "mixed frame has incomplete census owners")
    sizes = Counter()
    for row in receipt["resident_inventory"]:
        for owner in {(o["operator"], o["module"]) for o in row["owners"]}:
            sizes[owner] += row["byte_count"]
    return owner_index, sizes


def _frame_owners(frame, key, module, owner_index):
    """Return each census owner and its modeled size, if the schedule replaces that size."""
    if "lookup_resident" in frame:
        return []
    if "reference_operators" in frame:
        return [((op, module), n) for op, n in zip(frame["reference_operators"], frame["resident_by_rank"], strict=True)]
    return [(owner, None) for owner in owner_index[0][key, module]]


def _replay_accounting(priced, receipt, owner_index, point, digest):
    owners = set(map(tuple, priced["stock"]))
    containers, projections = dict(priced["fixed_frames"]), {}
    degree = receipt["scope"]["tensor_parallel"]
    live = [0] * degree
    host = None
    keys = []
    inventory = receipt["resident_inventory"]
    for module, members in priced["members"].items():
        key = frame_key(module, members, point["assignment"])
        if key not in priced["frames"]:
            key = f"{block_format_key({u: point['assignment'][u] for u in members})}/{module}"
        keys.append(key)
        frame = priced["frames"][key]
        if "lookup_resident" in frame:
            live = [n + x for n, x in zip(live, frame["lookup_resident"], strict=True)]
        host = frame.get("lookup_host_resident", host)
        for owner, size in _frame_owners(frame, key, module, owner_index):
            owners.add(owner)
            if size is not None:
                live[receipt["scope"]["operators"][owner[0]]["rank"]] += size - owner_index[1][owner]
        containers[module] = frame["container_bytes"]
        if frame.get("projections"):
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
    if host:  # Pinned host RAM that the selected lookup holds instead of CUDA bytes, at each world rank.
        rank_wire["embed_host_bytes_by_rank"] = host
    return dict(**rank_wire, **assignment_sidecar(priced, point["assignment"]), verdict="pass", point_id=point["point_id"], frontier_sha256=digest,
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
        require(inputs["catalog"] == replay_recipe["price"]["catalog"], "different recorded Wave 2C catalog")
    schedule_raw = None if history else pin(price_dir, priced["schedule"]).path.read_bytes()
    sources = None if history else _replay_sources(priced, price_dir, schedule_raw)
    receipt, combined, catalog_doc = _report_inputs(priced, sources)
    solve = solved["inputs"]
    assignments = {}
    if not history:
        accounting, physical, realized, plan = _stage3_inputs(priced, price_dir, sources, combined, solve, catalog_doc)
        allowed = _verified_variant_formats(priced, realized, physical.wire_health_escapes)
        require(solve["cases"].keys() == solved["cases"].keys(), "solved case roster differs")
    receipt_dir = pin(inputs_dir, inputs["receipt"]).path.parent
    catalogue = Wave2CRecords(catalog_doc) if history else catalog_doc["catalog"]

    def publish(source_dir, record, name):
        return write(output, track / name, pinned_bytes(source_dir, record))

    schedule = (publish(price_dir, priced["schedule"], "schedule.json") if history else
                write(output, track / "schedule.json", schedule_raw))
    del schedule_raw
    require(schedule["sha256"] == solved["inputs"]["schedule"]["sha256"] and is_sha256hex(inputs["receipt"]["sha256"])
            and inputs["receipt"]["sha256"] == solved["inputs"]["receipt"]["sha256"], "solve and price inputs differ")
    owner_index = _replay_owner_index(receipt, None if history else physical)
    cases = {}
    fixed_wire = sum(priced["fixed_frames"].values())

    def verify(name):
        case = solved["cases"][name]
        if history:
            return read_pin(solved_dir, case["frontier"])
        # Reprice the recorded points without a search. replay_pareto_v2 remains the full audit.
        return _replay_campaign_frontier(solved_dir, case, solve, name, sources, verify_frontier_v2)

    for name, frontier in _ordered_cases(solved["cases"], verify):
        case = solved["cases"][name]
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
                assignments[point_id] = point["assignment_sha256"]
            assign = publish(solved_dir, replay["assignment"], sub / "assignment.json")
            proposal = publish(solved_dir, replay["proposal"], sub / "replay_proposal.json")
            mapping = point["assignment"]
            require(codec.sha256(mapping) == point["assignment_sha256"] == assign["sha256"], "replayed assignment differs")
            proof = dict(**_replay_accounting(priced, receipt, owner_index, point, front["sha256"]),
                assignment=assign, proposal=proposal, payload_bpp=8 * (point["wire_bytes"] - fixed_wire) / priced["quantizable_params"],
                cached_blob_sha256={u: None if fmt in RAW_EMBEDDING_FORMATS and u in EMBEDDING_OWNERS else
                                    role_digest([r["blob_sha256"] for r in catalog_roles(catalogue, fmt, u)])
                                    for u, fmt in mapping.items()},
                source_wire_sha256={u: None if fmt == HOST_BF16_FORMAT and u in EMBEDDING_OWNERS else
                                    combined[u][fmt]["wire_sha256"] for u, fmt in mapping.items()})
            if priced["shared_bf16_bytes"]:
                proof["shared_bf16_bytes"] = priced["shared_bf16_bytes"]
                proof["wire_bytes_including_shared_bf16"] = point["wire_bytes"] + priced["shared_bf16_bytes"]
            points[point_id] = write(output, track / sub / "replay.json", codec.encoded(proof))
            if not history:
                curve.append(_stage3_curve_point(point, frontier, accounting, fixed_wire, priced))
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
        if "mtp_measurements" in spec:
            from .pact_mtp import select_mtp_tiers

            raw = pinned_bytes(base, spec["mtp_measurements"])
            picks = select_mtp_tiers(campaign_json(raw), cases=cases, assignments=assignments,
                mtp_plan=plan.get("mtp_plan"), tier=priced.get("platform_tier") or str(track),
                prices_sha256=anchors["prices_sha256"], solved_sha256=anchors["solved"]["sha256"],
                gate_trace_sha256=receipt["evidence"]["gate_trace"]["sha256"])
            result["mtp"] = dict(research_only=True, measurements=write(output, "mtp_measurements.json", raw), tiers=picks)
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
        cap = max(budget) if "max_resident_bytes" in point else sum(budget)
        rows.append(dict(point_id=point["point_id"], resident_budget_bytes=cap, resident_budget_by_rank=budget,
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
        price_dir = pin(base, refs["prices"]).path.parent
        summary_dir = pin(base, refs["summary"]).path.parent
        require("solved" in report, f"{name}: report requires a pinned solve summary")
        solve = campaign_solve_json(pinned_bytes(summary_dir, report["solved"]), stage="solved")["inputs"]
        sources = _replay_sources(prices, price_dir)
        receipt, combined, catalog_doc = _report_inputs(prices, sources)
        accounting, physical, realized, _ = _stage3_inputs(prices, price_dir, sources, combined, solve, catalog_doc)
        owner_index = _replay_owner_index(receipt, physical)
        track, = report["tracks"].values()
        require(track["cases"].keys() == solve["cases"].keys(), f"{name}: reported case roster differs")
        allowed = _verified_variant_formats(prices, realized, physical.wire_health_escapes)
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
            require(families.union(map(format_family, physical.fixed_families)) <= tier.allowed_families,
                    f"{name}: formats outside {tier.name} tier")
        cases = {}
        contracts = {}
        fixed_wire = sum(prices["fixed_frames"].values())

        def verify(case_name):
            return _verify_report_case(summary_dir, track["cases"][case_name], solve, case_name, sources,
                                       prices, receipt, owner_index)

        for case_name, (frontier, policy) in _ordered_cases(track["cases"], verify):
            label = f"{name}/{case_name}"
            require(frontier["complete"] and frontier["status"] == "complete" and frontier["points"],
                    f"{label}: requires a complete, nonempty frontier")
            contracts[case_name] = policy
            curve = [_stage3_curve_point(point, frontier, accounting, fixed_wire, prices) for point in frontier["points"]]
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


def _require_block_local_prices(receipt, modules):
    from .pact_release_schedule import require_block_local_backings
    require_block_local_backings(({o["module"] for o in r["owners"]} for r in receipt["resident_inventory"]), modules)


def _optimum_curve(solved, schedule, receipt, modules):
    """Join verified resident-capped optimum cases into one curve that holds both ends of the resident range."""
    require(all(f["goal"] == "optimum" and f["complete"] is True and f["status"] == "complete" and len(f["points"]) == 1
                and all(f["caps"][cap] is None for cap in ("wire", "placement", "latency_ms")) for f in solved),
            "catalog cases require complete optimum solves with one point and only a resident cap")
    scales = {f["loss_scale"] for f in solved}
    require(len(scales) == 1, "catalog cases have different loss scales")
    _require_block_local_prices(receipt, modules)
    fixed = schedule["fixed_resident"]
    blocks = schedule["blocks"]
    losses = [min(Fraction(row["loss"]) for row in block) for block in blocks]

    def lower_bound(optimal):
        return max(base + sum(min(row["resident_bytes"][rank] for row in block
                                  if not optimal or Fraction(row["loss"]) == best)
                              for block, best in zip(blocks, losses))
                   for rank, base in enumerate(fixed))

    points = sorted({p["point_id"]: p for f in solved for p in f["points"]}.values(),
                    key=lambda p: (max(p["resident_by_rank"]), p["loss"]))
    require(max(points[0]["resident_by_rank"]) == lower_bound(False), "catalog cases must reach the minimum resident bytes")
    scale = scales.pop()
    saturation = lower_bound(True)
    require(any(max(p["resident_by_rank"]) == saturation and Fraction(p["loss"], scale) == sum(losses) for p in points),
            "catalog cases must reach the minimum loss at its smallest resident bytes")
    return dict(loss_scale=scale, points=points)


def catalog_frontier(base, refs):
    """Replay a complete frontier, or resident-capped optimum cases, and verify the resident census."""
    priced = read_pin(base, refs["prices"])
    report = read_pin(base, refs["summary"])
    root = pin(base, refs["summary"]).path.parent
    track, = report["tracks"].values()
    require(("case" in refs) != ("cases" in refs), "catalog requires either case or cases")
    names = refs["cases"] if "cases" in refs else [refs["case"]]
    require(isinstance(names, list) and names and all(isinstance(name, str) for name in names)
            and len(set(names)) == len(names), "catalog cases must be a non-empty list of unique names")
    schedule = read_pin(root, track["schedule"])
    require(report.get("prices_sha256") == refs["prices"]["sha256"] and report["inputs"] == priced["inputs"]
            and report["scope_digest"] == priced["scope_digest"] == schedule["scope_digest"]
            and priced["schedule"]["sha256"] == track["schedule"]["sha256"],
            "catalog frontier and prices have different provenance")
    price_dir = pin(base, refs["prices"]).path.parent
    sources = _replay_sources(priced, price_dir)
    receipt, combined, catalog_doc = _report_inputs(priced, sources)
    require(receipt["inventory_basis"] == "resident_tensors", "catalog requires a resident tensor census")
    if "release_sharing" in refs or "release_sharing" in priced:
        _require_block_local_prices(receipt, priced["members"])
    solve = campaign_solve_json(pinned_bytes(root, report["solved"]), stage="solved")["inputs"]
    _, physical, realized, plan = _stage3_inputs(priced, price_dir, sources, combined, solve, catalog_doc)
    require(len(schedule["fixed_resident"]) == receipt["scope"]["tensor_parallel"], "catalog schedule rank count differs")
    allowed = _verified_variant_formats(priced, realized, physical.wire_health_escapes)
    require(track["allowed_formats"] == allowed, "catalog edition formats differ")
    owner_index = _replay_owner_index(receipt, physical)

    def verify(name):
        return _verify_report_case(root, track["cases"][name], solve, name, sources, priced, receipt, owner_index)[0]

    solved = [frontier for _, frontier in _ordered_cases(names, verify)]
    if "cases" in refs:
        frontier = _optimum_curve(solved, schedule, receipt, priced["members"].keys())
    else:
        frontier, = solved
        require(frontier["goal"] == "frontier" and frontier["complete"] is True and frontier["status"] == "complete"
                and frontier["points"] and all(value is None for value in frontier["caps"].values()),
                "catalog requires a complete, unconstrained Stage 3 frontier")
    # The catalog indexes frames by named roles. Campaign prices use producer order.
    frames = dict(priced["frames"])
    for menu in physical.blocks:
        if menu[0].time_source == "embedding_lookup_v1":
            continue
        for option in menu:
            module = option.operators[0].module
            key = frame_key(module, priced["members"][module], option.assignment)
            catalog_key = f"{block_format_key(option.assignment)}/{module}"
            if key != catalog_key and key in frames:
                require(frames.setdefault(catalog_key, frames[key]) == frames[key], "conflicting mixed frame prices")
    return priced | {"frames": frames}, schedule, frontier, _shared_catalog_pins(priced)


def _edition_prices(prices, schedule, edition):
    by_member = {frozenset(members): module for module, members in prices["members"].items()}
    menus = defaultdict(dict)
    for options in schedule["blocks"]:
        for row in options:
            module = by_member[frozenset(row["assignment"])]
            formats = row["assignment"]
            if module not in EMBEDDING_OWNERS:
                validate_role_formats(formats)
            require(all(tier_admits(edition, fmt, fixed=module in EMBEDDING_OWNERS) for fmt in formats.values()),
                    f"{edition} excludes a candidate format at {module}")
            fmt = block_format_key(formats)
            resident = max(row["resident_bytes"])
            require(fmt not in menus[module], "duplicate catalog block choice")
            require(prices["frames"][f"{fmt}/{module}"]["container_bytes"] == row["wire_bytes"],
                    f"schedule wire differs from the priced frame at {module}/{fmt}")
            menus[module][fmt] = row["wire_bytes"], resident, Fraction(row["loss"]), formats
    require(menus.keys() == prices["members"].keys(), "catalog block prices have incomplete coverage")
    return menus


def _catalog_curves(priced, variants, menus):
    """Return the loss scale, per-card frontier and replayed rank vectors for each retained assignment."""
    members = dict(sorted(priced["members"].items()))
    full = menus["blackwell"]
    scale = lcm(*(row[2].denominator for menu in full.values() for row in menu.values()))
    units = {unit for row in members.values() for unit in row}
    curves, vectors = {}, {}
    for edition, (_, _, frontier, _) in variants.items():
        candidates = []
        ranks = dict(frontier.get("release_ranks", {}))
        if "release_rows" in frontier:
            candidates.extend((resident, int(Fraction(loss) * scale), formats)
                              for _, _, resident, loss, formats in frontier["release_rows"])
        for point in (() if "release_rows" in frontier else frontier["points"]):
            assignment = point["assignment"]
            require(assignment.keys() == units, "frontier point has an incomplete block assignment")
            formats = tuple(block_format_key({unit: assignment[unit] for unit in row}) for row in members.values())
            require(all(fmt in menus[edition][block] for block, fmt in zip(members, formats)),
                    "frontier format is outside its edition menu")
            wire, loss = (sum(full[block][fmt][i] for block, fmt in zip(members, formats)) for i in (0, 2))
            require(wire + sum(priced["fixed_frames"].values()) == point["wire_bytes"]
                    and loss == Fraction(point["loss"], frontier["loss_scale"]),
                    "catalog prices differ from replayed frontier point")
            ranks[formats] = point["resident_by_rank"]
            candidates.append((max(ranks[formats]), int(loss * scale), formats))
        curves[edition] = rows = []
        for row in sorted(candidates):
            if not rows or row[1] < rows[-1][1]:
                rows.append(row)
        for _, _, formats in candidates if "release_rows" in frontier else rows:
            vector = ranks[formats]
            if len(vector) > 1:
                require(vectors.setdefault(codec.sha256(formats), vector) == vector, "edition rank census differs")
    return scale, curves, vectors


def _release_rows(variants, scale):
    return {edition: [(name, cap, (resident, int(Fraction(loss) * scale), fmts))
                      for name, cap, resident, loss, fmts in frontier["release_rows"]]
            for edition, (_, _, frontier, _) in variants.items() if "release_rows" in frontier}


def _packaged_curves(curves, releases):
    return curves | {edition: [r for _, _, r in rows] for edition, rows in releases.items()}


def _frontier_pairs(members, curves):
    return {(module, fmt) for rows in curves.values() for _, _, formats in rows
            for module, fmt in zip(members, formats, strict=True)}


def _campaign_prices(spec, base):
    require(spec["variants"].keys() == set(EDITIONS), "supply a16, fp8 and Blackwell reports")
    variants = {edition: catalog_frontier(base, spec["variants"][edition]) for edition in EDITIONS}
    black, _, _, provenance = variants["blackwell"]
    menus = {edition: _edition_prices(prices, schedule, edition)
             for edition, (prices, schedule, _, _) in variants.items()}
    require(all(shared == provenance and prices["members"] == black["members"]
                and prices.get("alphabet_tables") == black.get("alphabet_tables")
                and prices.get("alphabet_refs") == black.get("alphabet_refs")
                and prices.get("stored_frames") == black.get("stored_frames")
                and prices["fixed_frames"] == black["fixed_frames"] and prices["quantizable_params"] == black["quantizable_params"]
                and prices.get("unified_memory") == black.get("unified_memory")
                for prices, _, _, shared in variants.values()), "editions have different Stage 0–2 inputs")
    root = Path(black["input_directory"])
    topology = read_pin(root, black["inputs"]["topology"])
    plan = read_pin(root, black["inputs"]["plan_inputs"])
    for module, fmt in sidecar_formats(plan).items():
        key = f"{fmt}/{module}"
        require(all(other["frames"][key] == black["frames"][key] for other, _, _, _ in variants.values()),
                f"edition sidecar frame evidence differs at {key}")
    roster = {block["module"]: {fmt for _, fmt in block["candidate_formats"]} for block in topology["blocks"]}
    if "adaptive" in (black["inputs"].get("continuous") or {}):
        roster = {name: set(fs) for name, fs in black["adaptive_formats"].items()}
    if "formats" in (emb := plan.get("embedding", {})):
        roster[emb["owner"]] = set(embedding_menu(emb, resolve_unified_memory((plan, black["inputs"]), black.get("platform_tier"))))
    require(roster.keys() == menus["blackwell"].keys(), "Blackwell block roster differs from topology")
    escapes = variants["blackwell"][1].get("wire_health_escapes", {})
    for module, full in menus["blackwell"].items():
        actual = {fmt for _, _, _, roles in full.values() for fmt in roles.values()}
        failed = {f for u in black["members"][module] for f in escapes.get(u, ())}
        require(roster[module] - failed <= actual <= roster[module],
                f"Blackwell format menu differs from topology at {module}")
    fixed = topology["fixed_wire_manifest"]
    for edition, (prices, _, _, _) in variants.items():
        allowed = None if prices.get("allowed_formats") is None else set(prices["allowed_formats"])
        require(allowed is None or all(tier_admits(edition, fmt, fixed=fmt in fixed.values() or fmt in RAW_EMBEDDING_FORMATS
                                                   or is_mcw1_format(fmt))
                                       for fmt in allowed),
                f"{edition} declares an excluded format")
        for module, fmt in fixed.items():
            require(tier_admits(edition, fmt, fixed=True)
                    and (allowed is None or fmt in allowed or fmt in ("BF16", "PASSTHROUGH")),
                    f"{edition} excludes fixed format {fmt} at {module}")
        keys = [f"{fmt}/{module}" for module, fmt in fixed.items() if fmt not in ("BF16", "PASSTHROUGH")]
        for module, full in menus["blackwell"].items():
            expected = {fmt: row for fmt, row in full.items()
                        if all(tier_admits(edition, f, fixed=module in EMBEDDING_OWNERS) for f in row[3].values())}
            require(menus[edition][module] == expected and (
                allowed is None or all(set(row[3].values()) <= allowed for row in expected.values())),
                f"{edition} must keep its measured Tessera menu")
            keys.extend(f"{fmt}/{module}" for fmt in expected)
        for key in keys:
            require(black["frames"][key] == prices["frames"][key], f"edition frame evidence differs at {key}")
    for edition, (prices, schedule, frontier, _) in variants.items():
        refs = spec["variants"][edition]
        sharing = refs.get("release_sharing", prices.get("release_sharing"))
        if sharing is None:
            continue
        from .pact_release_schedule import verified_release_rows

        root = Path(prices["input_directory"])
        inputs = prices["inputs"]
        policy = refs.get("release_policy", inputs.get("release_sharing", inputs.get("continuous", {}).get("release_sharing")))
        require(policy is not None, "release packaging requires a bound policy")
        report = (read_pin(base, sharing) if "release_sharing" in refs
                  else read_pin(pin(base, refs["prices"]).path.parent, sharing))
        catalog = read_pin(root, inputs["catalog"])["catalog"]
        rows = verified_release_rows(policy, report, schedule, catalog, plan, members=prices["members"], frames=prices["frames"])
        frontier["release_rows"] = [(name, max(r["cap_by_rank"]), max(r["resident_by_rank"]), loss, formats)
                                    for (name, _, _, loss, formats), r in zip(rows, report["releases"], strict=True)]
        frontier["release_ranks"] = {row[-1]: r["resident_by_rank"] for row, r in zip(rows, report["releases"], strict=True)}
    return black, variants, menus, provenance, topology


def _measured_embedding_resident_bytes(priced, runtime_module):
    """Sum unique Stage 2 stock CUDA backings owned by an embedding_gather runtime module."""
    source = Path(priced["input_directory"])
    receipt = exact_receipt_json(pinned_bytes(source, priced["inputs"]["receipt"]))
    fixed = set(map(tuple, priced["stock"]))
    targets = {runtime_module, runtime_module + ".gather"}
    totals = [0] * receipt["scope"]["tensor_parallel"]
    for row in receipt["resident_inventory"]:
        owners = {(owner["operator"], owner["module"]) for owner in row["owners"]}
        if any(module in targets for _, module in owners & fixed):
            totals[row["rank"]] += row["byte_count"]
    return totals


def _resident_backings(priced, prices_path, shards):
    """Project each rank of the replayed census onto the published frame shards."""
    source = Path(priced["input_directory"])
    receipt = exact_receipt_json(pinned_bytes(source, priced["inputs"]["receipt"]))
    schedule = PhysicalSchedule.read(pin(prices_path.parent, priced["schedule"]))
    index = _replay_owner_index(receipt, schedule)
    scope = receipt["scope"]
    degree = scope["tensor_parallel"]
    by_owner, modeled = defaultdict(set), defaultdict(set)
    private = {}
    for (block, fmt), shard in shards.items():
        key = f"{fmt}/{block}"
        if "lookup_resident" in priced["frames"][key]:
            for rank, size in enumerate(priced["frames"][key]["lookup_resident"]):
                private[shard, rank] = size
        for owner, size in _frame_owners(priced["frames"][key], key, block, index):
            if size is None:
                by_owner[owner].add(shard)
            else:
                modeled[owner].add(shard)
                private[shard, scope["operators"][owner[0]]["rank"]] = size
    fixed = set(map(tuple, priced["stock"]))
    backings = defaultdict(lambda: [0] * degree)
    for row in receipt["resident_inventory"]:
        rank = row["rank"]
        owners = {(owner["operator"], owner["module"]) for owner in row["owners"]}
        # A modeled choice inherits only the anchor's shared backings, including any in the fixed floor.
        shared = set().union(*(modeled[o] for o in owners)) if len(owners) > 1 else set()
        for shard in shared:
            private[shard, rank] -= row["byte_count"]
        if owners & fixed:
            backings[()][rank] += row["byte_count"]
        else:
            selected = tuple(sorted(shared.union(*(by_owner[owner] for owner in owners))))
            if selected:
                backings[selected][rank] += row["byte_count"]
    for (shard, rank), size in private.items():
        require(size >= 0, f"modeled resident bytes below shared backings for {shard}")
        if size:
            backings[shard,][rank] += size
    return [[list(names), sizes[0] if degree == 1 else sizes] for names, sizes in sorted(backings.items())]


def _catalog_parallelism(plan, topology, fit=None):
    """Bind the export fit to the plan and every declared topology dimension."""
    require(fit is None or isinstance(fit, dict) and "tp_size" in fit, "missing catalog tp_size")
    dimensions = {"tp_size": plan.get("tensor_parallel")}
    if "expert_parallel" in plan or "expert_parallel" in topology or "ep_size" in topology or "ep_size" in (fit or {}):
        dimensions["ep_size"] = plan.get("expert_parallel", 1)
    if fit is not None and dimensions.get("ep_size", 1) > 1:
        require("ep_size" in fit, "missing catalog ep_size")
    degree = campaign_rank_count(plan, topology, fit or {})
    if dimensions.get("ep_size", 1) > 1 and plan.get("stacks"):
        dimensions["world_size"] = degree
    if "fixed_resident" in topology:
        # The header-only plan has TP estimates until the routed owners are known.
        count = len(topology["fixed_resident"])
        estimate = "world_size" not in topology and ("profile" in plan or not plan.get("stacks"))
        require(count == degree or (estimate and count == dimensions["tp_size"]),
                "catalog topology rank count differs")
    if fit is not None and "ranks" in fit:
        require_campaign_fit_ranks(plan, fit)
    return dimensions


def _catalog_source(spec, spec_base, priced):
    from .pact_campaign_offload import authenticated_fixed_source, mtp_source_identities

    base = Path(priced["input_directory"])
    inputs = priced["inputs"]
    plan = read_pin(base, inputs["plan_inputs"])
    require_tessera_plan(plan, "catalog packaging")
    _catalog_parallelism(plan, read_pin(base, inputs["topology"]))
    require(plan["topology_sha256"] == inputs["topology"]["sha256"]
            and plan["engine_options"].get("language_model_only") is True
            and not plan["engine_options"].get("speculative_config"), "catalog requires a text-only Stage 3 baseline")
    catalog = read_pin(base, inputs["catalog"])
    require(catalog["plan_inputs"]["sha256"] == inputs["plan_inputs"]["sha256"], "wire catalog plan differs")
    source_files = read_pin(base, catalog["source_files"])
    identities, config = authenticated_fixed_source(plan, source_files)
    fixed = dict(bytes=plan["fixed_source_bytes"], tensors=identities,
                 ple_weight_map=plan["shared_files"].get("weight_map", {}))
    if plan.get("file_backed_tables") and fixed["ple_weight_map"]:
        hashes = {k: row["sha256"] for k, row in plan["shared_files"]["files"].items()}
        require(set(hashes.values()) <= set(source_files.values()), "offloaded shard differs from source SHA-256")
        fixed["ple_shards"] = hashes
    if set(RAW_EMBEDDING_FORMATS).intersection((emb := plan.get("embedding", {})).get("formats", ())):
        fixed["lookup_source"] = identities.pop(emb["tensor"])
    if (override := spec.get("mtp_source")) is not None:
        fixed["mtp_source"], fixed["tensors"] = mtp_source_identities(plan, spec_base, override, source_files, identities)
    return plan, config, fixed, catalog


def _sidecar_shard(parts, expected):
    """Hash the canonical package shard and its wire tensors from the same export bytes."""
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name, (record, (_, start, end)) in parts.items():
        header[name] = dict(dtype=record["dtype"], shape=record["shape"], data_offsets=[offset, offset + end - start])
        offset += end - start
    raw = codec.encoded(header)
    raw += b" " * (-len(raw) % 8)
    shard, digests = IncrementalSha256(), {}
    shard.update(len(raw).to_bytes(8, "little") + raw)
    for name, (_, (path, start, end)) in parts.items():
        tensor = IncrementalSha256()
        with open(path, "rb") as source:
            source.seek(start)
            while start < end:
                data = source.read(min(end - start, 4 << 20))
                require(data, f"short sidecar read at {name}")
                tensor.update(data)
                shard.update(data)
                start += len(data)
        digests[name] = tensor.hexdigest()
    require(shard.hexdigest() == expected, "sidecar shard differs from the spec export")
    return digests


def _authenticate_frames(spec, base, catalog, recipe, priced, plan, topology, shards):
    from .pact_checkpoint_files import (
        frame_identity, frame_price_identity, operative_frame_scales, require_sidecar_frames, tensor_parts,
    )

    owners = block_owners(plan, topology, config=recipe["config"])
    require(codec.encoded(recipe["block_owners"]) == codec.encoded(owners), "frame owners differ from the spec")
    fixed = {m: topology["fixed_wire_manifest"][m] for m in priced["fixed_frames"]}
    sidecars = sidecar_formats(plan)
    pinned = {(block, catalog.fixed_formats[name]): name for name, block in recipe["fixed_blocks"].items()}
    require(pinned.keys() == (fixed | sidecars).items(), "fixed frame inventory differs from the spec")
    if sidecars:
        # The catalog supplies shard hashes. The first bound export supplies the corresponding tensor spans.
        arm = min(spec["exports"], key=lambda a: a["binding"]["sha256"])
        binding = read_pin(base, arm["binding"])
        checkpoint = base / arm["checkpoint"]
        manifest = read_pin(checkpoint, dict(path="tessera_serving_manifest.json", sha256=binding["manifest_sha256"]))
        headers = {}
    for (block, fmt), name in (shards | pinned).items():
        row = recipe["shards"][name]
        if fmt in RAW_EMBEDDING_FORMATS:
            emb = plan["embedding"]
            require(block == emb["owner"] and row["tensors"] == [emb["tensor"]] and not row["modules"]
                    and row["payload_bytes"] == priced["frames"][f"{fmt}/{block}"]["container_bytes"]
                    and row.get("host_pinned") == (host_pinned_record(emb["tensor"], emb["shape"], plan["tensor_parallel"])
                                                   if fmt == HOST_BF16_FORMAT else None)
                    and row.get("embed_placement") in (("device",) if fmt == "BF16" and priced.get("unified_memory") is False
                                                       else (None, "device") if fmt == "BF16" else (None,)),
                    "raw embedding shard differs from plan")
            continue
        (native, module), = row["modules"].items()
        require((native, row.get("runtime_module", native)) == owners[block], f"frame owner differs at {name}")
        if block in EMBEDDING_OWNERS and block not in sidecars:
            price = priced["frames"][f"{fmt}/{block}"]
            tp = plan["tensor_parallel"]
            emb = plan["embedding"]
            carry = module_carry_bytes(module)  # an MCW1 kind 1 shard holds the carries that Stage 2 priced
            expected_tp = encoded_rank_bytes(emb, fmt, carry)
            tp_bytes = module["resident_bytes_by_rank"]  # TP-sharded; world rank r holds shard r % tp
            world = tp * (plan.get("expert_parallel", 1) if plan.get("stacks") else 1)
            require(isinstance(tp_bytes, list) and len(tp_bytes) == tp and tp_bytes == expected_tp
                    and carry == price.get("carry_blob_bytes_by_rank")
                    and [tp_bytes[r % tp] for r in range(world)] == price["lookup_resident"],
                    "embedding shard rank bytes differ")
            for arm in spec["exports"]:
                export = read_pin(base, arm["binding"])
                directory = base / arm["checkpoint"]
                doc = read_pin(directory, dict(path="tessera_serving_manifest.json", sha256=export["manifest_sha256"]))
                if doc["modules"].get(native) == module:
                    parts = tensor_parts(directory, export["tensors"], row["tensors"], {})
                    digests = _sidecar_shard(parts, catalog.shards[name]["sha256"])
                    require_sidecar_frames(priced, {block: module | dict(source_module=native, format=fmt)}, digests)
                    break
            else:
                raise ValueError("missing embedding export in the spec")
        elif block in sidecars:
            require(codec.encoded(module) == codec.encoded(manifest["modules"][native]),
                    f"sidecar manifest differs from the spec at {name}")
            parts = tensor_parts(checkpoint, binding["tensors"], row["tensors"], headers)
            digests = _sidecar_shard(parts, catalog.shards[name]["sha256"])
            info = module | dict(source_module=native, format=fmt)
            require_sidecar_frames(priced, {block: info}, digests)
        else:
            price = priced["frames"][f"{fmt}/{block}"]
            actual = frame_identity(module, operative_frame_scales(native, module), modeled="reference_operators" in price)
            require(module["container_bytes"] == priced["fixed_frames"].get(block, price.get("container_bytes"))
                    and codec.encoded(actual) == codec.encoded(frame_price_identity(price)),
                    f"frame differs from the spec price at {block}/{fmt}")


def authenticate_catalog_recipe(spec_path, catalog, recipe):
    """Check the recipe against the external campaign inputs."""
    path = Path(spec_path).resolve(strict=True)
    base = path.parent
    spec = campaign_json(path.read_bytes())
    require(catalog.index["flagship"] == campaign_label(spec["flagship"]), "flagship differs from the spec")
    assets = catalog.table["assets"]
    require(assets.keys() == spec["assets"].keys() and set(spec.get("required_loader_assets", ())) <= assets.keys(),
            "loader asset roster differs from the spec")
    for name, ref in spec["assets"].items():
        record = assets[name]
        require(record["sha256"] == ref["sha256"] and record["bytes"] == ref.get("byte_count", record["bytes"]),
                f"loader asset differs from the spec at {name}")
    priced, variants, menus, provenance, topology = _campaign_prices(spec, base)
    require(catalog.index["stage0_2"] == provenance, "Stage 0–2 provenance differs from the spec")
    scale, curves, vectors = _catalog_curves(priced, variants, menus)
    require(vectors == catalog.table.get("resident_by_rank", {}), "catalog rank vectors differ from replay")
    shards = {(block, catalog.formats[fmt]): catalog.names[shard]
              for block, menu in catalog.table["blocks"].items() for fmt, shard, *_ in menu}
    releases = _release_rows(variants, scale)
    require(shards.keys() == _frontier_pairs(sorted(priced["members"]), _packaged_curves(curves, releases)),
            "catalog block inventory differs from the spec frontiers")
    for edition, rows in curves.items():
        published = [catalog.select(resident, edition) for resident in catalog.resident[edition]]
        require(catalog.table["loss_scale"] == scale
                and [(choice.resident_bytes, choice.loss_ticks, choice.formats) for choice in published] == rows,
                f"{edition} frontier differs from the spec")
    require(catalog.table.get("release_rows", {}).keys() == releases.keys(), "catalog release editions differ")
    for edition, rows in releases.items():
        stored = catalog.table["release_rows"][edition]
        require(list(sorted(stored)) == sorted(name for name, _, _ in rows), "catalog release names differ")
        for name, cap, (resident, loss, formats) in rows:
            choice = catalog.select(cap, edition, release=name)
            require((choice.budget_bytes, choice.resident_bytes, choice.loss_ticks, choice.formats)
                    == (cap, resident, loss, formats) and stored[name][0] == cap, "catalog release assignment differs")
        tiers = catalog.index["tiers"]
        for vision, mtp in ((False, False), (True, False), (False, True), (True, True)):
            ladder = edition + ("-vl" if vision else "") + ("-mtp" if mtp else "")
            expected = []
            for label, cap, _ in rows:
                name = edition + "-" + label + ladder[len(edition):]
                tier = tiers.get(name)
                if tier is None:
                    require(vision or mtp, "catalog omitted a named text release")
                    continue
                require((tier.get("release"), tier["budget_bytes"], tier["edition"], tier["vision"], tier["mtp"])
                        == (label, cap, edition, vision, mtp), "named tier differs from the release policy")
                if tier["native_revision"] is not None:
                    expected.append(name)
            require(catalog.index.get("release_ladders", {}).get(ladder, []) == expected,
                    "native release order differs from the release policy")
    plan, config, fixed, producer = _catalog_source(spec, base, priced)
    parallel = _catalog_parallelism(plan, topology, catalog.parallelism)
    require(parallel == catalog.parallelism, "catalog parallelism differs from the plan")
    require(codec.encoded(recipe["fixed_source"]) == codec.encoded(fixed),
            "fixed source inventory differs from the spec")
    require(codec.sha256(config) == recipe["config_sha256"], "source config differs from the spec")
    for arm in spec.get("exports", ()):
        binding = read_pin(base, arm["binding"])
        manifest = read_pin(base / arm["checkpoint"],
                            dict(path="tessera_serving_manifest.json", sha256=binding["manifest_sha256"]))
        if "merged_from" in manifest:
            require_merged_partition(manifest, binding["files"], require_digests=True)
    _authenticate_frames(spec, base, catalog, recipe, priced, plan, topology, shards)
    require(recipe["optional_residency"] == _optional_residency(spec, base, priced, variants),
            "optional residency differs from the spec")
    prices = pin(base, spec["variants"]["blackwell"]["prices"]).path
    require(recipe["resident_backings"] == _resident_backings(priced, prices, shards),
            "resident backings differ from the spec")
    return catalog_stored_blobs(producer["catalog"])


def _optional_residency(spec, base, priced, variants):
    from .pact_campaign_offload import mtp_source_stamp

    refs = spec["optional_resident_bytes"]
    # An MTP head from a second source binds its enabled census to that source; the body baseline keeps Stage 0-3.
    head_source = dict(mtp_source_sha256=None if (override := spec.get("mtp_source")) is None else
                       codec.sha256(mtp_source_stamp(override)))
    require(refs.keys() == set(OPTIONAL_HEADS), "supply vision and MTP residency receipts or null")
    inputs = priced["inputs"]
    catalog = read_pin(Path(priced["input_directory"]), inputs["catalog"])
    baselines = {point["assignment_sha256"]: point["resident_by_rank"][0]
                 for _, _, frontier, _ in variants.values() for point in frontier["points"]}
    result = {}
    for component, ref in refs.items():
        if ref is None:
            continue
        row = read_pin(base, ref)
        binding = dict(basis="unique_cuda_resident_tensors", scope_digest=priced["scope_digest"],
                       plan_inputs_sha256=inputs["plan_inputs"]["sha256"], source_files_sha256=catalog["source_files"]["sha256"])
        head_binding = head_source if component == "mtp" else {}
        require(row["schema"] == "prismaquant.pact_checkpoint_catalog.optional_residency.v1" and row["component"] == component
                and all(row.get(key) == value for key, value in (binding | head_binding).items()),
                f"{component} resident receipt scope differs")
        assignment = row["baseline_assignment_sha256"]
        binding["body_assignment_sha256"] = assignment
        baseline, _ = _census_resident(base, row["baseline_census"], binding, None)
        body, head = _census_resident(base, row["enabled_census"], binding | head_binding, component)
        require(body == baseline, f"{component} changed the body backings")
        require(baselines.get(assignment) == sum(baseline.values()) and head > 0,
                f"{component} resident receipt does not reconcile to the text-only frontier")
        result[component] = dict(bytes=head, sha256=ref["sha256"])
    return result


def _census_resident(base, ref, binding, component):
    from .pact_campaign_receipt import canonical_owners

    doc = read_pin(base, ref)
    require(all(doc.get(key) == value for key, value in binding.items()) and doc["component"] == component
            and type(doc["rank"]) is int and doc["rank"] == 0, "optional census scope or body assignment differs")
    backings, owners, body, head = set(), set(), {}, 0
    for row in doc["backings"]:
        name, size = row["backing"], row["byte_count"]
        logical = canonical_owners(row)
        require(isinstance(name, str) and name and name not in backings and type(size) is int and size > 0
                and type(row["rank"]) is int and row["rank"] == 0 and logical
                and all(isinstance(key, str) and key for owner in logical for key in owner)
                and len(set(logical)) == len(logical) and owners.isdisjoint(logical),
                "invalid optional census backing")
        backings.add(name)
        owners.update(logical)
        prefixes = {"visual", "vision"} if component == "vision" else {"mtp"}
        if component and all(
                any(key.removeprefix("model.").partition(".")[0] in prefixes for key in (module, tensor))
                for _, module, tensor in logical):
            head += size
        else:
            body[logical] = size
    total = sum(body.values()) + head
    require(type(doc["resident_cuda_bytes"]) is int and 0 < total == doc["resident_cuda_bytes"],
            "optional census total differs from unique backings")
    return body, head
