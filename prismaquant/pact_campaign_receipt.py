"""Assemble the signed boundary and checkpoint prices measured by Stage 2."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from math import ceil, isfinite, sqrt
from operator import itemgetter
from statistics import mean, stdev

from .commingling_receipt import ComminglingScope, load_commingling_penalties
from .digests import DIRECT_ASCII_STRICT as codec
from .pact_campaign_io import campaign_label, campaign_json, fit_placements, placement_layout, pin, read_pin, require, write
from .pact_campaign_io import (
    normalize_stage2_native_extensions, require_campaign_runtime, require_contract_native_extensions,
    require_plan_serving_image, validate_native_extensions,
)
from .pact_v2_schedule_builder import assemble_commingling_receipt
from .student_t import student_t_upper_tail


def _require_group_name(block, module):
    group = block.get("group_name")
    require(isinstance(group, str) and group and "->" not in group,
            f"invalid or missing topology group_name for {module}")
    return group


def structural_edge_id(blocks, left, right):
    return f"{_require_group_name(blocks[left], left)}->{_require_group_name(blocks[right], right)}"


def pool_boundary_observations(cases):
    """Pool rep-aligned (sum_ab, sum_aa, count) boundary sums across arms weighted by physical occurrence count."""
    return [
        (sum(ab for ab, _, _ in values) / sum(n for _, _, n in values),
         sum(aa for _, aa, _ in values) / sum(n for _, _, n in values))
        for values in zip(*cases, strict=True)
    ]


def canonical_owners(row):
    return tuple(sorted((owner["operator"], owner["module"], owner["tensor"]) for owner in row["owners"]))


def combined_backings(censuses, phases, rank):
    stock = f"rank{rank}/stock" if rank else "stock"
    operators, by_owner, observed = {}, {}, []
    for census in censuses:
        local = {key: {**op, "launches": {p: op["launches"][p] for p in phases}}
                 for key, op in census["operators"].items()}
        local[stock] = {
            "rank": rank, "modules": census["fixed_modules"], "family": "stock", "structure": "dense",
            "quantizer": "stock", "role_order": ["storage"], "role_rows": [1], "columns": 1,
            "reference_rungs": [1], "alias": "stock",
            "launches": {p: ["stock.storage_inventory", "stock"] for p in phases},
        }
        local_rows = []
        local_owners = set()
        for row in census["backings"]:
            owners = canonical_owners(row)
            size = row["byte_count"]
            require(owners and not local_owners.intersection(owners), "Duplicate or empty live backing")
            local_owners.update(owners)
            local_rows.append((size, owners))
            merged = set(owners)
            for owner in owners:
                if owner in by_owner:
                    previous_size, previous_owners = by_owner[owner]
                    require(previous_size == size, f"Live storage size differs across censuses for {owner}")
                    merged.update(previous_owners)
            for owner in merged:
                by_owner[owner] = (size, merged)
        require({owner[0] for owner in local_owners} == local.keys(),
                "Resident inventory has a missing operator")
        require(sum(row["byte_count"] for row in census["backings"]) == census["resident_cuda_bytes"],
                "Census total differs from its backings")
        for label, op in local.items():
            require(operators.setdefault(label, op) == op, f"Operator geometry or launch differs for {label}")
        observed.append((census["arm"], set(local), sorted(local_rows)))
    merged_rows = sorted({(size, tuple(sorted(owners))) for size, owners in by_owner.values()})
    for arm, labels, expected in observed:
        projection = [(size, tuple(owner for owner in owners if owner[0] in labels))
                      for size, owners in merged_rows]
        require(sorted(row for row in projection if row[1]) == expected,
                f"Logical storage projection differs from the live census for {arm}")
    rows = []
    for size, owners in merged_rows:
        rows.append({"rank": rank, "backing": f"census-{len(rows):05d}", "byte_count": size,
                     "owners": [dict(zip(("operator", "module", "tensor"), owner, strict=True))
                                for owner in owners]})
    return operators, rows


@lru_cache(maxsize=32)
def paired_critical_value(df):
    # The 97.5th percentile is below 3 for the required eight or more pairs.
    lo, hi = 0., 3.
    for _ in range(54):
        mid = (lo + hi) / 2
        if student_t_upper_tail(mid, df) > .025:
            lo = mid
        else:
            hi = mid
    return hi


def paired_observation(pairs):
    ab, aa = zip(*pairs, strict=True)
    n = len(aa)
    require(n >= 8 and all(isfinite(x) for x in (*ab,*aa)), "invalid paired trial population")
    center = mean(ab)
    half = paired_critical_value(n-1) * stdev(ab) / sqrt(n)
    return dict(mean_ms=center,ci95_ms=[center-half,center+half],matched_aa_q95_ms=sorted(map(abs,aa))[ceil(.95*n)-1])


def compiled_decode_phase_names(graph_mode, phase_shapes):
    """Return single-token decode phase names (M == batch_size) under full_replay CUDA graphs."""
    if graph_mode != "full_replay":
        return frozenset()
    return frozenset(p for p, s in phase_shapes.items() if s["M"] == s["batch_size"])


def slowest_rank_trials(rank_trials, *, compiled_decode_phases=frozenset()):
    """Take the slowest measured rank for each synchronous event span."""
    combined = []
    for ranks in zip(*rank_trials, strict=True):
        first = ranks[0]
        require(all((r["phase"], r["rep"], r["order"]) ==
                    (first["phase"], first["rep"], first["order"]) for r in ranks),
                "different trial order across ranks")
        draw = dict(first)
        compiled_decode = first["phase"] in compiled_decode_phases
        for side in ("A", "B"):
            values = [row[side] for row in ranks]
            order = first["order"]
            if compiled_decode:
                for value in values:
                    require(set(value) == {"isolated", "whole", "graph_replays"}
                            and type(value["graph_replays"]) is int and value["graph_replays"] == 1
                            and value["isolated"].keys() == set(order)
                            and all(type(n) in (int, float) and isfinite(n) and n > 0
                                    for n in [value["whole"], *value["isolated"].values()]),
                            "invalid compiled CUDA graph event draw")
                draw[side] = dict(
                    isolated={m: max(v["isolated"][m] for v in values) for m in values[0]["isolated"]},
                    whole=max(v["whole"] for v in values),
                    graph_replays=1,
                )
            else:
                for value in values:
                    require(value["joined"].keys() == value["right"].keys() == set(order[1:])
                            and value["left"].keys() == set(order[:-1]) and value["isolated"].keys() == set(order)
                            and all(isfinite(n) and n > 0 for n in [value["whole"], *value["joined"].values(),
                                *value["left"].values(), *value["right"].values(), *value["isolated"].values()]), "invalid CUDA event draw")
                draw[side] = {key: {m: max(v[key][m] for v in values) for m in values[0][key]}
                              for key in ("joined", "left", "right", "isolated")}
                draw[side]["whole"] = max(v["whole"] for v in values)
        combined.append(draw)
    return combined


def fit_histogram(plan, trace, fit):
    """Count fit-token routes for every expert, including experts with zero draws."""
    histogram = {}
    for layout in plan["stacks"].values():
        layer, experts = layout["layer"], layout["experts"]
        ids = trace[f"fit.layers.{layer}.topk_ids"]
        require(ids.ndim == 3 and ids.shape[:2] == fit.shape and not ids.is_floating_point()
                and 0 <= int(ids.min()) <= int(ids.max()) < experts, "invalid fit routing trace")
        counts = ids.flatten().long().bincount(minlength=experts).tolist()
        histogram.update({f"{layer}/{expert}": count for expert, count in enumerate(counts)})
    return histogram


def check_source_spans(populations, spans):
    if not spans:
        return
    require(spans.keys() == populations.keys(), "missing source token spans on one split")
    by_document = defaultdict(list)
    for split, rows in spans.items():
        count, width = populations[split].shape
        require(isinstance(rows, list) and len(rows) == count, "source token span population differs")
        for row in rows:
            corpus, document, start, end = (row[k] for k in ("corpus", "document", "start", "end"))
            require(all(isinstance(k, str) and k for k in (corpus, document))
                    and type(start) is int and type(end) is int and start >= 0 and end-start == width,
                    "invalid source token span")
            by_document[corpus, document].append((start, end, split))
    for intervals in by_document.values():
        ends = {"fit": 0, "gate": 0}
        for start, end, split in sorted(intervals):
            other = "gate" if split == "fit" else "fit"
            require(start >= ends[other], "fit and gate source token spans overlap")
            ends[split] = max(ends[split], end)


def _whole_tuple_observations(censuses, synchronous, operators, ticks_per_ms):
    samples = defaultdict(list)
    for rank_censuses in censuses.values():
        for census in rank_censuses:
            if census["placement"]["layout"] == "alternating":
                continue
            for phase, times in synchronous[census["arm"]].items():
                for key, op in census["operators"].items():
                    module, = op["modules"]
                    if module in times:
                        samples[phase, key, module].append(Fraction(str(times[module])))
    rows = []
    for (phase, key, module), times in sorted(samples.items()):
        op = operators[key]
        reader = dict(operator=key, module=module, lane=op["launches"][phase], reference_rungs=op["reference_rungs"])
        rows.append(dict(phase=phase, readers=[reader], ticks=round(mean(times) * ticks_per_ms)))
    return rows


def assemble_stage2(spec, base, output):
    evidence = {}
    def copy(key, ref):
        raw = pin(base,ref).path.read_bytes()
        bound = write(output, key + ".data", raw)
        require(bound["sha256"] == ref["sha256"], f"changed measurement at {key}")
        evidence[key] = bound
        return raw
    plan = read_pin(base,spec["plan_inputs"])
    topo = read_pin(base,spec["topology"])
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different Stage 2 topology")
    blocks = {b["module"]:b for b in topo["blocks"]}
    if plan["stacks"]:
        from .pact_campaign_io import captured_trace
        captured_trace(plan, spec, base)
        copy("route_capture", spec["route_capture"])
    else:
        require("route_capture" not in spec and "routing_traces" not in spec, "routing evidence differs from topology")
    for key in ("fit_ids","gate_ids","routing_traces"):
        if key in spec:
            copy(key,spec[key])
    from safetensors import safe_open
    from .tensor_digests import token_ids_int32_sha256

    populations, spans = {}, {}
    if "source_token_spans" in spec:
        contract = campaign_json(copy("source_token_spans", spec["source_token_spans"]))
        require(contract.keys() == {"fit", "gate"}, "missing source token spans on one split")
        for split, record in contract.items():
            require(record["ids_sha256"] == evidence[split+"_ids"]["sha256"], "source token spans bind different IDs")
            spans[split] = record["rows"]
    for split in ("fit", "gate"):
        with safe_open(output/evidence[split+"_ids"]["path"], framework="pt", device="cpu") as reader:
            ids = reader.get_tensor("input_ids")
            metadata = reader.metadata() or {}
            if "source_token_spans" in metadata:
                rows = campaign_json(metadata["source_token_spans"])
                require(spans.setdefault(split, rows) == rows, "source token spans differ from contract")
        require(ids.ndim == 2 and ids.numel() and not ids.is_floating_point() and not ids.is_complex()
                and ids.min().item() >= 0 and ids.max().item() < 2**31, "invalid token window")
        populations[split] = ids
    check_source_spans(populations, spans)
    window_ids = {s:{token_ids_int32_sha256([row]) for row in ids} for s,ids in populations.items()}
    require(window_ids["fit"].isdisjoint(window_ids["gate"]), "fit and gate token windows overlap")
    coordinates, synchronous = {}, {}
    ranks = range(plan["tensor_parallel"])
    observed_binaries = {str(r): {} for r in ranks}
    censuses = defaultdict(list)
    boundaries, checkpoints = defaultdict(list), defaultdict(lambda:defaultdict(list))
    group_geometry = {}
    runtime, phases, prime, order, phase_shapes = None,None,None,None,None
    assignments = {"fit":set(), "gate":set()}
    for arm, records in spec["arms"].items():
        campaign_label(arm)
        copy(f"manifest/{arm}",records["manifest"])
        if len(ranks) > 1:
            producer = campaign_json(copy(f"export/{arm}",records["export_binding"]))
            require(producer["manifest_sha256"] == records["manifest"]["sha256"]
                    and producer["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"]
                    and producer["source_files_sha256"] == spec["source_files"]["sha256"]
                    and len(producer["rank_frames"]) == len(ranks), "different producer rank manifest")
        rank_trials = []
        arm_inputs = None
        arm_launches = None
        for r in ranks:
            suffix = f"/rank-{r}" if len(ranks)>1 else ""
            census = campaign_json(copy(f"census/{arm}{suffix}",records["census"][r]))
            trials = campaign_json(copy(f"trials/{arm}{suffix}",records["trials"][r]))
            require(trials["census_sha256"] == records["census"][r]["sha256"], "trial census differs")
            if len(ranks) > 1:
                expected = {m:sum(f["bytes"] for f in table.values()) for m,table in producer["rank_frames"][r].items()}
                require(census["export_binding_sha256"] == records["export_binding"]["sha256"]
                        and census["rank_frames_sha256"] == codec.sha256(producer["rank_frames"][r])
                        and census["rank_wire_bytes"] == expected, "rank wire differs from producer manifest")
            inputs = census["measurement"]
            require(inputs.get("route_capture_sha256") == evidence.get("route_capture", {}).get("sha256"),
                    "different route capture in measured census")
            require(inputs.get("source_token_spans_sha256") == evidence.get("source_token_spans", {}).get("sha256"),
                    "different or missing source token spans contract")
            placement = census["placement"]
            layout = placement["layout"]
            order_digest = placement.get("execution_order", {}).get("sha256")
            require((layout == "uniform" or order_digest) and inputs.get("execution_order_sha256") == order_digest,
                    "different or missing bootstrap execution order")
            split = "gate" if layout == "alternating" else "fit"
            require(inputs["split"] == split and inputs["ids_sha256"] == evidence[split+"_ids"]["sha256"]
                    and inputs["source_files_sha256"] == spec["source_files"]["sha256"]
                    and inputs["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"]
                    and inputs["routing_sha256"] == (evidence["routing_traces"]["sha256"] if "routing_traces" in evidence else None),
                    "different arm calibration or topology")
            require((arm,r,records["manifest"]["sha256"]) == (census["arm"],census["rank"],census["checkpoint_manifest_sha256"])
                    and runtime in (None,census["runtime"]) and prime in (None,census["isolated_stream_prime_cycles"]), "different arm runtime")
            runtime,prime = census["runtime"],census["isolated_stream_prime_cycles"]
            for filename, digest in validate_native_extensions(census.get("native_extensions")).items():
                observed_binaries[str(r)].setdefault(filename, set()).add(digest)
            require(runtime["tp"] == len(ranks), "measured world size differs from topology")
            require(prime > 0 and trials["prime_cycles"] == prime and trials["measurement"] == inputs, "different trial calibration or stream prime")
            shapes = {k:dict(M=len(c["windows"])*c["context_length"],batch_size=len(c["windows"]),context_length=c["context_length"])
                      for k,c in inputs["phases"].items()}
            require(coordinates.setdefault(split, inputs["phases"]) == inputs["phases"], "ordered phase coordinates differ")
            for coords in inputs["phases"].values():
                windows, length = coords["windows"], coords["context_length"]
                ids = populations[split]
                require(windows and all(type(i) is int and 0 <= i < len(ids) for i in windows)
                        and type(length) is int and 0 < length <= ids.shape[1], "invalid phase coordinates")
                window_ids[split].update(token_ids_int32_sha256([ids[i,:length]]) for i in windows)
            require(window_ids["fit"].isdisjoint(window_ids["gate"]), "fit and gate measured token windows overlap")
            require(phase_shapes in (None,shapes), "phase coordinates differ")
            phases,phase_shapes = tuple(shapes),shapes
            censuses[r].append(census)
            rank_trials.append(trials["rows"])
            require(arm_inputs in (None, inputs), "different trials across ranks")
            arm_inputs = inputs
            by_name = {op["modules"][0]:op for op in census["operators"].values()}
            for name, op in by_name.items():
                if name in blocks:
                    group = _require_group_name(blocks[name], name)
                    geom = (op["structure"], tuple(op["role_rows"]), op["columns"])
                    require(group_geometry.setdefault((r, group), geom) == geom,
                            f"topology group_name {group!r} pools heterogeneous operator geometry at {name}")
            launches = {name: (op["family"], op["launches"]) for name, op in by_name.items()}
            require(arm_launches in (None, launches), "different native launches across ranks")
            arm_launches = launches
        graph_mode = runtime.get("graph_mode", "none")
        compiled_decode_phases = compiled_decode_phase_names(graph_mode, phase_shapes)
        combined = slowest_rank_trials(rank_trials, compiled_decode_phases=compiled_decode_phases)
        variable = {k: op for k, op in by_name.items() if k in blocks}
        families = tuple(sorted({op["family"] for op in by_name.values()}))
        trace = combined[0]["order"]
        require(set(trace) == variable.keys() and placement_layout([variable[m]["family"] for m in trace]) == layout,
                "placement layout differs from the measured operator order")
        identity = tuple((m, by_name[m]["family"], by_name[m]["reference_rungs"], by_name[m].get("activation_contract")) for m in trace)
        assignments[split].add(codec.sha256(identity))
        require(assignments["fit"].isdisjoint(assignments["gate"]), "held-out assignment duplicates fit")
        for phase in phases:
            rows = [v for v in combined if v["phase"]==phase]
            require([v["rep"] for v in rows]==list(range(inputs["reps"])) and len(rows)>=8,"incomplete paired trials")
            synchronous.setdefault(arm,{})[phase] = {
                name:mean(draw[side]["isolated"][name] for draw in rows for side in ("A","B")) for name in rows[0]["order"]}
            pairs,whole = defaultdict(list),[]
            arm_edges = None
            for row in rows:
                trace = row["order"]
                require(order in (None,trace) and set(trace)==variable.keys() and len(trace)==len(variable), "different live order")
                order = trace
                if phase not in compiled_decode_phases:
                    prices=defaultdict(list)
                    sequence = []
                    for left,right in zip(trace,trace[1:]):
                        edge=(structural_edge_id(blocks, left, right),tuple(by_name[left]["launches"][phase]),tuple(by_name[right]["launches"][phase]))
                        a,b=(d["joined"][right]-d["left"][left]-d["right"][right] for d in (row["A"],row["B"]))
                        prices[edge].append(((a+b)/2,b-a))
                        sequence.append(edge)
                    require(arm_edges in (None, sequence), "different edge sequence across reps")
                    arm_edges = sequence
                    for edge,v in prices.items():
                        pairs[edge].append((sum(ab for ab,_ in v), sum(aa for _,aa in v), len(v)))
                else:
                    arm_edges = []
                a,b=(d["whole"]-sum(d["isolated"].values()) for d in (row["A"],row["B"]))
                whole.append(((a+b)/2,b-a))
            if layout!="alternating":
                for edge,values in pairs.items():
                    boundaries[phase,*edge].append(values)
            checkpoints[phase,families][layout].append((whole,arm_edges,Counter(op["family"] for op in by_name.values())))
    require(order and set(blocks) <= set(order), "missing block trace")
    solver_order = [n for n in order if n in blocks]
    evidence["synchronous_isolated"] = write(output,"isolated.json",codec.encoded(synchronous))
    edges = [[structural_edge_id(blocks, l, r),l,r] for l,r in zip(solver_order,solver_order[1:])]
    trace = dict(edges=edges) if edges else dict(edges=edges, order=solver_order)
    evidence["trace"] = write(output,"trace.json",codec.encoded(trace))
    binaries = normalize_stage2_native_extensions(observed_binaries, runtime)
    protocol_doc = dict(
        census_isolated_stream_prime_cycles=prime,
        trial_isolated_stream_prime_cycles=prime,
        gate_phases=coordinates.get("gate", coordinates["fit"]),
        arms=spec["arms"],
        native_extensions=binaries,
    )
    if "built_extensions_sha256" in runtime:
        protocol_doc["built_extensions_sha256"] = runtime["built_extensions_sha256"]
    evidence["protocol"] = write(output, "protocol.json", codec.encoded(protocol_doc))
    operators,backings = {},[]
    for rank in ranks:
        ops,rows=combined_backings(censuses[rank],phases,rank)
        operators.update(ops)
        backings.extend(rows)
    histogram = {}
    if plan["stacks"]:
        from .pact_campaign_io import read_tensors
        histogram = fit_histogram(plan, read_tensors(output, evidence["routing_traces"]), populations["fit"])
    files = read_pin(base, spec["source_files"])
    graph_mode = runtime.get("graph_mode", "none")
    forward_compiled = bool(runtime.get("forward_compiled", False))
    measured = dict(checkpoint_sha256=next(iter(files.values())) if len(files)==1 else codec.sha256(files),
        kernel_build_sha256=codec.sha256(dict(packages=runtime["packages"], native_extensions=binaries)),
        rank_ownership=[f"rank{r}" for r in ranks], fixed_launches={p: [] for p in phases},
        timing_rule="slowest_rank_paired_cuda_events", workload_denominator="input_tokens_per_operator_invocation",
        tensor_parallel=len(ranks), phases=phase_shapes, operators=operators,
        routing_histogram=histogram, structure="routed_moe" if histogram else "dense", runtime_flags=runtime["flags"],
        runtime_image_digest=runtime["image_digest"],tessera_commit=runtime["tessera_commit"],contract_sha256=runtime["contract_sha256"],
        execution_mode=runtime["execution_mode"],tessera_serve_mode="resident",tessera_e4m3_decode_once=runtime["decode_once"],
        forward_compiled=forward_compiled,profile_sha256=spec["plan_inputs"]["sha256"],protocol_sha256=evidence["protocol"]["sha256"],
        routing_trace_sha256=evidence.get("routing_traces",{}).get("sha256"),required_fused_strata=spec.get("required_fused_strata", spec["scope"].get("required_fused_strata", [])))
    if graph_mode != "none":
        measured["graph_mode"] = graph_mode
    image = spec.get("runtime_image", spec.get("image"))
    if image is not None:
        require(spec.get("image", image) == image, "different requested runtime image")
        measured["runtime_image"] = image
    expected = spec["scope"]
    require(expected.get("graph_mode", "none") == graph_mode, "requested graph_mode differs from measurement")
    if "serving_source_sha256" in runtime:
        measured["serving_source_sha256"] = runtime["serving_source_sha256"]
    require("serving_source_sha256" not in expected or
            expected["serving_source_sha256"] == runtime.get("serving_source_sha256"),
            "requested serving_source_sha256 differs from measurement")
    for field in expected.keys() & measured.keys():
        require(expected[field] == measured[field], f"requested {field} differs from measurement")
    scope = expected | measured
    parsed=ComminglingScope.parse(scope)
    _, _, contract, image = require_campaign_runtime(
        parsed.tessera_commit, parsed.contract_sha256, parsed.serving_source_sha256,
        parsed.runtime_image_digest, image=parsed.runtime_image)
    require_plan_serving_image(plan, image, contract=contract)
    require_contract_native_extensions(binaries, contract)
    evidence["resident_tensors"]=write(output,"backings.json",codec.encoded(dict(scope_sha256=parsed.digest(),
                                     modules={k:v["modules"] for k,v in operators.items()},backings=backings)))
    def pooled(cases):
        return [tuple(map(mean,zip(*values,strict=True))) for values in zip(*cases,strict=True)]
    boundary_rows = [dict(phase=ph,edge=edge,left=left,right=right,observation=dict(**paired_observation(pool_boundary_observations(v)),
                     evidence="protocol",aa_evidence="protocol")) for (ph,edge,left,right),v in boundaries.items()]
    mixed_specs = spec.get("mixed_specs", plan.get("mixed_specs", {}))
    mixed_capture = any(len(set(op["reference_rungs"])) > 1 for op in operators.values())
    ticks_per_ms = 1_000_000
    if mixed_specs or mixed_capture:
        rows = _whole_tuple_observations(censuses, synchronous, operators, ticks_per_ms)
        evidence["measured_whole_tuple"] = write(output, "measured-tuples.json", codec.encoded(rows))
    require(parsed.tensor_parallel == 1 or not (mixed_specs or mixed_capture or spec.get("fused_models"))
            or "catalog" in spec, "mixed TP prices require the producer catalog")
    if "catalog" in spec:
        catalog = campaign_json(copy("producer_catalog", spec["catalog"]))
        require(catalog["plan_inputs"]["sha256"] == spec["plan_inputs"]["sha256"],
                "producer catalog belongs to a different plan")
    models = spec.get("fused_models", [])
    require(isinstance(models, list) and (models or not parsed.required_fused_strata), "missing fused timing models")
    for key, ref in spec.get("fused_evidence", {}).items():
        require(key not in evidence and key not in ("measured_whole_tuple", "producer_catalog")
                and key == campaign_label(key), "duplicate fused model evidence")
        copy(key, ref)
    args=dict(fused_models=models, scope=scope,ticks_per_ms=ticks_per_ms,evidence=evidence,inventory_basis="resident_tensors",
              resident_inventory=[dict(b,evidence="resident_tensors") for b in backings],boundary_rows=boundary_rows)
    frozen=assemble_commingling_receipt(**args).receipt["boundary_rows"]
    costs={(v["phase"],v["edge"],tuple(v["left"]),tuple(v["right"])):v["price"]["admitted_ticks"] for v in frozen}
    checkpoint_rows=[]
    for (phase,families),layouts in checkpoints.items():
        mixed = len(families) > 1
        fit = fit_placements(layouts)
        require(fit and (not mixed or len(layouts["alternating"])==1), "missing warm or held-out placement")
        if mixed:
            held = layouts["alternating"]
            fit = fit_placements(layouts, [held[0][2]], counts=itemgetter(2))
            require(fit, "held-out family counts differ")
        def residual(cases):
            corrected=[]
            for rows,edges,counts in cases:
                offsets=[costs.get((phase,*k)) for k in edges]
                if None in offsets:
                    return None
                offset=sum(offsets)/args["ticks_per_ms"]
                corrected.append([(ab-offset,aa) for ab,aa in rows])
            return pooled(corrected)
        fit_values=residual(fit)
        obs=dict(mean_ms=0,ci95_ms=None,matched_aa_q95_ms=None,evidence="protocol",aa_evidence=None)
        if fit_values is not None:
            obs.update(paired_observation(fit_values),aa_evidence="protocol")
            if mixed:
                if (held_values:=residual(held)) is not None:
                    obs["held_out"]=paired_observation([(a-b,c-d) for (a,c),(b,d) in zip(held_values,fit_values,strict=True)])
        checkpoint_rows.append(dict(phase=phase,active_set=families,observation=obs))
    built=assemble_commingling_receipt(**args,checkpoint_rows=checkpoint_rows)
    rec=write(output,"commingling_penalties.json",built.raw_bytes)
    write(output,"scope.json",codec.encoded(scope))
    load_commingling_penalties(output/rec["path"],expected_sha256=rec["sha256"],expected_scope=scope,evidence_root=output)
    write(output,"receipt.pin.json",codec.encoded(rec))
