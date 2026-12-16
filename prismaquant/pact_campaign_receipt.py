"""Assemble the signed boundary and checkpoint prices measured by Stage 2."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from math import ceil, floor, isfinite, sqrt
from operator import itemgetter
import re
from statistics import mean, stdev

from .commingling_receipt import (
    ComminglingScope, RoutedClassAdditiveModel, _window_uniform, expert_role_indices, load_commingling_penalties,
)
from .contract_checks import exact_json_equals
from .digests import DIRECT_ASCII_STRICT as codec, is_sha256hex
from .pact_campaign_io import (
    campaign_label, campaign_json, catalog_roles, fit_placements, pin, pinned_bytes, placement_layout, read_pin, recorded_trace_digests, require, role_digest, trace_digests, write,
)
from .pact_campaign_io import (
    Stage2TokenWindows, normalize_stage2_native_extensions, require_campaign_runtime, require_contract_native_extensions,
    require_plan_serving_image, stage2_split, validate_native_extensions,
)
from .pact_campaign_plan import require_group_name, structural_edge_id
from .pact_campaign_ranks import campaign_rank_count, producer_fit, producer_parallelism, require_campaign_fit_ranks, require_expert_ranks
from .pact_checkpoint_files import bind_stored_blob, require_stored_blobs
from .pact_v2_schedule_builder import assemble_commingling_receipt
from .student_t import student_t_upper_tail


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
            require(type(size) is int and size > 0 and owners and not local_owners.intersection(owners),
                    "Duplicate or empty live backing")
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
        require(exact_json_equals(sum(row["byte_count"] for row in census["backings"]), census["resident_cuda_bytes"]),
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


def _duration_ms(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def _matches_prime(prime, trials):
    return type(prime) is int and prime > 0 and exact_json_equals(trials.get("prime_cycles"), prime)


def _phase_trials(trials, phase, reps):
    rows = [row for row in trials if row.get("phase") == phase]
    require(len(rows) >= 8 and exact_json_equals(reps, len(rows)) and all(row.get("rep") == i for i, row in enumerate(rows)),
            f"incomplete paired trials at {phase}")
    return rows


def paired_observation(pairs):
    ab, aa = zip(*pairs, strict=True)
    n = len(aa)
    require(n >= 8 and all(type(x) in (int, float) and isfinite(x) for x in (*ab, *aa)), "invalid paired trial population")
    center = mean(ab)
    half = paired_critical_value(n-1) * stdev(ab) / sqrt(n)
    return dict(mean_ms=center,ci95_ms=[center-half,center+half],matched_aa_q95_ms=sorted(map(abs,aa))[ceil(.95*n)-1])


_RESERVED_FIT_EVIDENCE = frozenset((
    "protocol", "trace", "resident_tensors", "synchronous_isolated", "affine_latency",
    "measured_whole_tuple", "producer_catalog", "routing_traces",
    "isolated", "receipt", "backings", "commingling_penalties", "scope",
    "fit_ids", "gate_ids", "fit_trace", "gate_trace", "route_capture", "source_token_spans",
))


def _parse_pos_int_key(key, label):
    require(isinstance(key, str) and key.isdigit() and str(int(key)) == key and int(key) > 0,
            f"invalid positive integer {label} key {key!r}")
    return int(key)


def _read_paired_ab_ms(source, base, *, phase, lane, op, scope, require_pinned_arms=False,
                       expected_measurement=None, expected_runtime=None, expected_binaries=None, expected_prime=None,
                       expected_manifests=None):
    require(isinstance(source, dict), "routed fit measurement source must be a JSON object")
    if set(source) == {"samples_ab_ms"}:
        require(not require_pinned_arms, "Stage 2 routed_class_fit requires pinned {trials, census, module} measurements")
        raw = source["samples_ab_ms"]
        require(isinstance(raw, list) and len(raw) >= 8, "routed fit requires at least 8 paired A/B samples")
        pairs = []
        for item in raw:
            require(isinstance(item, (list, tuple)) and len(item) == 2 and all(map(_duration_ms, item)),
                    "invalid paired A/B sample")
            pairs.append((float(item[0]), float(item[1])))
        return pairs, None, ()
    require({"trials", "census", "module"} <= set(source) <= {"trials", "census", "module", "manifest"},
            "routed fit source must specify either samples_ab_ms or {trials, census, module}")
    trials_pins, census_pins, module = source["trials"], source["census"], source["module"]
    manifest_pin = source.get("manifest")
    require(manifest_pin is not None or not require_pinned_arms, "Stage 2 routed fit arm requires its manifest pin")
    if manifest_pin is not None:
        read_pin(base, manifest_pin)
    degree = scope.tensor_parallel
    require(isinstance(module, str) and module in op.modules and isinstance(trials_pins, list) and isinstance(census_pins, list)
            and len(trials_pins) == len(census_pins) == degree,
            "routed fit arm measurement requires one trial and census pin per TP rank for an operator module")
    rank_series, arm_profiles, pin_refs, arm_run = [], None, [], None
    expected_phase = scope.phases[phase]
    compiled = scope.graph_mode == "full_replay" and expected_phase.single_token_decode
    for r, (t_pin, c_pin) in enumerate(zip(trials_pins, census_pins, strict=True)):
        census_doc = read_pin(base, c_pin)
        trial_doc = read_pin(base, t_pin)
        rt = census_doc.get("runtime", {})
        meas = trial_doc.get("measurement", {})
        prime = census_doc.get("isolated_stream_prime_cycles")
        manifest_sha = census_doc.get("checkpoint_manifest_sha256")
        require(trial_doc.get("census_sha256") == c_pin["sha256"] and exact_json_equals(census_doc.get("rank"), r)
                and _matches_prime(prime, trial_doc) and (expected_prime is None or exact_json_equals(prime, expected_prime))
                and is_sha256hex(manifest_sha)
                and (manifest_pin is None or manifest_sha == manifest_pin["sha256"])
                and exact_json_equals(meas, census_doc.get("measurement"))
                and meas.get("split") == "fit"
                and meas.get("plan_inputs_sha256") == scope.profile_sha256
                and meas.get("routing_sha256") == scope.routing_trace_sha256,
                "routed fit trial does not match its rank census or Stage 2 plan")
        # A fit arm is a uniform or blocked placement; its order digest, when named, is a real SHA-256.
        placement = census_doc.get("placement")
        layout = placement.get("layout") if isinstance(placement, dict) else None
        order_doc = placement.get("execution_order") if layout else None
        order = order_doc.get("sha256") if isinstance(order_doc, dict) else None
        arm_name = census_doc.get("arm")
        require(layout in ("uniform", "blocked")
                and ("execution_order" not in placement or is_sha256hex(order))
                and (layout == "uniform" or order is not None)
                and ("execution_order_sha256" not in meas or order is not None)
                and meas.get("execution_order_sha256") == order
                and isinstance(arm_name, str) and arm_name
                and (expected_manifests or {}).get(arm_name, manifest_sha) == manifest_sha,
                "routed fit census execution order or Stage 2 arm manifest differs")
        # Every rank's file must come from the one run the max below pools (as Stage 2's arm loop requires).
        run = (meas, layout, order, arm_name, manifest_sha)
        require(arm_run is None or exact_json_equals(arm_run, run),
                "routed fit ranks come from different runs (measurement, placement, arm or manifest)")
        arm_run = run
        ph = meas.get("phases", {}).get(phase)
        require(isinstance(ph, dict) and isinstance(ph.get("windows"), list) and ph["windows"]
                and all(type(i) is int and i >= 0 for i in ph["windows"])
                and type(ph.get("context_length")) is int and ph["context_length"] > 0
                and len(ph["windows"]) == expected_phase.batch_size
                and ph["context_length"] == expected_phase.context_length
                and len(ph["windows"]) * ph["context_length"] == expected_phase.M,
                f"routed fit phase shape at {phase} differs from Stage 2 scope")
        if expected_measurement is not None:
            require(recorded_trace_digests(meas) == recorded_trace_digests(expected_measurement),
                    "routed fit measurement trace digests differ from Stage 2 scope")
            for mkey in ("source_files_sha256", "ids_sha256", "route_capture_sha256", "source_token_spans_sha256"):
                require(meas.get(mkey) == expected_measurement.get(mkey),
                        f"routed fit measurement {mkey} differs from Stage 2 scope")
            require(ph == expected_measurement["phases"][phase],
                    f"routed fit phase coordinates at {phase} differ from Stage 2 scope")
        ext = validate_native_extensions(census_doc.get("native_extensions"))
        if expected_binaries is not None:
            exp_bin = expected_binaries.get(str(r))
            require(isinstance(exp_bin, dict) and ext.keys() == exp_bin.keys() and all(
                (ext[f] == v if isinstance(v, str) else ext[f] in v) for f, v in exp_bin.items()),
                f"routed fit census native_extensions at rank {r} differ from Stage 2 binaries")
        if expected_runtime is not None:
            require(exact_json_equals(rt, expected_runtime), "routed fit census runtime differs from Stage 2 scope")
        else:
            require(exact_json_equals(rt.get("tp"), degree)
                    and rt.get("contract_sha256") == scope.contract_sha256
                    and rt.get("tessera_commit") == scope.tessera_commit
                    and rt.get("image_digest") == scope.runtime_image_digest
                    and rt.get("serving_source_sha256") == scope.serving_source_sha256
                    and rt.get("execution_mode") == scope.execution_mode
                    and rt.get("graph_mode", "none") == scope.graph_mode
                    and bool(rt.get("forward_compiled", False)) == scope.forward_compiled
                    and rt.get("decode_once") == scope.tessera_e4m3_decode_once
                    and rt.get("flags") == dict(scope.runtime_flags),
                    "routed fit census runtime differs from Stage 2 scope")
        rec = census_doc.get("launch_records", {}).get(phase, {}).get(module)
        require(isinstance(rec, dict) and rec.get("state") == "served" and rec.get("reason") is None
                and [rec.get("symbol"), rec.get("decoder")] == list(lane)
                and rec.get("contract") == op.activation_contract,
                f"routed fit census launch at {phase}/{module} differs from model lane")
        matched_ops = [o for o in census_doc.get("operators", {}).values()
                       if isinstance(o, dict) and o.get("modules") == [module]]
        require(len(matched_ops) == 1, f"routed fit census missing unique operator for {module}")
        op_c = matched_ops[0]
        rungs = op_c.get("reference_rungs")
        require(exact_json_equals(op_c.get("rank"), r) and op_c.get("structure") == "routed_moe"
                and op_c.get("family") == op.family
                and op_c.get("activation_contract") in (None, op.activation_contract)
                and exact_json_equals(op_c.get("columns"), op.columns)
                and exact_json_equals(op_c.get("role_rows"), op.role_rows)
                and tuple(op_c.get("role_order", ())) == op.role_order
                and isinstance(rungs, list) and len(rungs) == len(op.role_order)
                and all(type(v) is int and v > 0 for v in rungs),
                f"routed fit census operator geometry differs at {module}")
        triples = [(rungs[g], rungs[u], rungs[d]) for g, u, d in expert_role_indices(op.role_order)]
        require(all(g == u for g, u, _ in triples), f"routed fit census splits gate and up rungs at {module}")
        rank_profiles = tuple((g, d) for g, _, d in triples)
        require(arm_profiles in (None, rank_profiles), f"routed fit expert rungs differ across TP ranks at {module}")
        arm_profiles = rank_profiles
        series = []
        for row in _phase_trials(trial_doc.get("rows", ()), phase, meas.get("reps")):
            require(module in _trial_spans(row, compiled)["isolated"], f"invalid isolated routed fit draw at {phase}/{module}")
            series.append((float(row["A"]["isolated"][module]), float(row["B"]["isolated"][module])))
        rank_series.append(series)
        pin_refs.append((t_pin, c_pin))
    pairs = [(max(a for a, _ in draws), max(b for _, b in draws)) for draws in zip(*rank_series, strict=True)]
    return pairs, arm_profiles, tuple(pin_refs)


def _paired_tick_summary(pairs, *, ticks_per_ms, min_ticks):
    mean_exact = sum((Fraction(str(a)) + Fraction(str(b))) / 2 for a, b in pairs) / len(pairs)
    ticks = round(mean_exact * ticks_per_ms)
    ab = [(a + b) / 2 for a, b in pairs]
    aa = [abs(b - a) for a, b in pairs]
    n = len(pairs)
    half_exact = Fraction(str(paired_critical_value(n - 1) * stdev(ab) / sqrt(n)))
    aa_exact = Fraction(str(sorted(aa)[ceil(.95 * n) - 1]))
    lo = floor((mean_exact - half_exact) * ticks_per_ms)
    hi = ceil((mean_exact + half_exact) * ticks_per_ms)
    band = floor(aa_exact * ticks_per_ms)
    require(ticks >= min_ticks and lo >= min_ticks and lo <= ticks <= hi and band >= 0,
            "invalid paired routed tick interval")
    return ticks, [lo, hi], band


def _operator_routing_histogram(op, scope):
    experts = len(expert_role_indices(op.role_order))
    expected = None
    for module in op.modules:
        layer = re.search(r"(?:^|\.)layers\.(\d+)\.", module)
        prefix = f"{layer[1]}/" if layer else ""
        layer_weights = {k: n for k, n in scope.routing_histogram.items()
                         if (k.startswith(prefix) if prefix else "/" not in k)}
        require(layer_weights.keys() == {f"{prefix}{e}" for e in range(experts)},
                f"routing histogram missing or extra experts for {module}")
        weights = [layer_weights[f"{prefix}{e}"] for e in range(experts)]
        require(expected in (None, weights), "routing histogram differs across operator modules")
        expected = weights
    require(expected is not None and sum(expected) > 0, "empty operator routing histogram")
    return expected


def fit_routed_class_models(fit_spec, base, *, scope: ComminglingScope, ticks_per_ms: int = 1_000_000,
                            default_evidence_key: str = "routed_fit", require_pinned_arms: bool = False,
                            expected_measurement=None, expected_runtime=None, expected_binaries=None,
                            expected_prime=None, expected_manifests=None, audit_pins=None):
    """Deterministically fit and verify routed_class_additive_v1 models from pinned paired Stage 2 measurements."""
    require(type(ticks_per_ms) is int and ticks_per_ms > 0, "invalid ticks_per_ms")
    require(isinstance(fit_spec, dict), "routed_class_fit must be a JSON object or pin")
    if {"path", "sha256"} <= set(fit_spec) <= {"path", "sha256", "byte_count"}:
        fit_base = pin(base, fit_spec).path.parent
        raw_fit = pinned_bytes(base, fit_spec)
        if "byte_count" in fit_spec:
            require(type(fit_spec["byte_count"]) is int and len(raw_fit) == fit_spec["byte_count"],
                    "routed_class_fit byte_count mismatch")
        doc = campaign_json(raw_fit)
        if audit_pins is not None:
            audit_pins.append((base, "spec", fit_spec))
    else:
        fit_base = base
        doc = fit_spec
    require(isinstance(doc, dict) and set(doc) <= {"schema", "evidence_key", "models"}
            and doc.get("schema") == "prismaquant.routed_class_fit.v1",
            "invalid routed_class_fit schema or fields")
    evidence_key = doc.get("evidence_key", default_evidence_key)
    require(isinstance(evidence_key, str) and evidence_key == campaign_label(evidence_key)
            and evidence_key not in _RESERVED_FIT_EVIDENCE,
            f"invalid routed_class_fit evidence_key {evidence_key!r}")
    specs = doc.get("models")
    require(isinstance(specs, list) and specs, "routed_class_fit requires a non-empty models list")

    fitted_models, control_captures, held_out_captures = [], [], []
    seen_models = set()
    for entry in specs:
        require(isinstance(entry, dict)
                and set(entry) == {"operator", "phase", "lane", "reference", "w13_controls", "w2_controls", "class_controls", "held_out"},
                "invalid routed_class_fit model entry fields")
        op_key, phase = entry["operator"], entry["phase"]
        require(op_key in scope.operators and phase in scope.phases, f"unknown routed fit operator/phase {op_key}/{phase}")
        op = scope.operators[op_key]
        require(op.structure == "routed_moe" and len(set(op.coordinates)) == 1,
                f"routed_class_fit requires a uniform routed reference operator: {op_key}")
        ref_q = op.reference_rungs[0]
        lane = entry["lane"]
        require(isinstance(lane, list) and len(lane) == 2 and all(isinstance(s, str) and s for s in lane),
                "invalid routed fit launch pair")
        model_key = (op_key, phase, tuple(lane))
        require(model_key not in seen_models, f"duplicate routed fit model {model_key}")
        seen_models.add(model_key)

        min_ticks = int(scope.phases[phase].single_token_decode)
        weights = _operator_routing_histogram(op, scope)
        total_weight = sum(weights)
        read_kw = dict(phase=phase, lane=lane, op=op, scope=scope, require_pinned_arms=require_pinned_arms,
                       expected_measurement=expected_measurement, expected_runtime=expected_runtime,
                       expected_binaries=expected_binaries, expected_prime=expected_prime,
                       expected_manifests=expected_manifests)
        control_profiles = {((ref_q, ref_q),) * len(weights)}
        control_pin_shas = set()

        def _record_audit(refs, source):
            if audit_pins is not None:
                for t_pin, c_pin in refs:
                    audit_pins.append((fit_base, "trials", t_pin))
                    audit_pins.append((fit_base, "census", c_pin))
                if source.get("manifest") is not None:
                    audit_pins.append((fit_base, "manifest", source["manifest"]))

        ref_pairs, ref_profiles, ref_refs = _read_paired_ab_ms(entry["reference"], fit_base, **read_kw)
        _record_audit(ref_refs, entry["reference"])
        control_pin_shas.update((t["sha256"], c["sha256"]) for t, c in ref_refs)
        if ref_profiles is not None:
            require(ref_profiles == ((ref_q, ref_q),) * len(weights),
                    "routed fit reference arm rungs differ from reference_q256")
        ref_ticks, _, _ = _paired_tick_summary(ref_pairs, ticks_per_ms=ticks_per_ms, min_ticks=min_ticks)
        require(ref_ticks > 0, "routed fit reference_ticks must be positive")
        uniform = _window_uniform(tuple(lane))

        def _fit_group(raw_map, label, *, identity_coord=None, adjust=None):
            require(isinstance(raw_map, dict), f"routed fit {label} must be an object")
            measured, raw_obs = {}, {}
            for raw_k, src in raw_map.items():
                coord = _parse_pos_int_key(raw_k, label)
                require(coord not in measured, f"duplicate {label} coordinate {coord}")
                pairs, profiles, refs = _read_paired_ab_ms(src, fit_base, **read_kw)
                _record_audit(refs, src)
                control_pin_shas.update((t["sha256"], c["sha256"]) for t, c in refs)
                raw_ticks, _, _ = _paired_tick_summary(pairs, ticks_per_ms=ticks_per_ms, min_ticks=min_ticks)
                if adjust is not None:
                    adjusted, extra = adjust(coord, raw_ticks, profiles)
                else:
                    adjusted, extra = raw_ticks, {}
                require(adjusted >= min_ticks, f"invalid adjusted timing for routed fit {label}[{coord}]")
                measured[coord] = adjusted
                raw_obs[coord] = {"group": label, "coordinate": coord, "ticks": raw_ticks, **extra}
            if identity_coord is not None:
                if identity_coord in measured:
                    require(measured[identity_coord] == ref_ticks,
                            f"routed fit {label}[{identity_coord}] differs from reference_ticks")
                else:
                    measured[identity_coord] = ref_ticks
                    raw_obs[identity_coord] = {"group": label, "coordinate": identity_coord, "ticks": ref_ticks}
            require(measured, f"empty routed fit {label}")
            coords = sorted(measured)
            deltas = [{"rung": c, "delta_ticks": measured[c] - ref_ticks, "lane": list(lane)} for c in coords]
            obs_rows = [raw_obs[c] for c in coords]
            return coords, deltas, obs_rows

        def _check_proj(group):
            def _adj(coord, raw_ticks, profiles):
                expected = ((coord, ref_q) if group == "w13" else (ref_q, coord),) * len(weights)
                control_profiles.add(expected)
                if profiles is not None:
                    require(profiles == expected, f"routed fit {group}[{coord}] arm rungs differ from {expected[0]}")
                return raw_ticks, {}
            return _adj

        w13_rungs, w13_deltas, w13_obs = _fit_group(entry["w13_controls"], "w13", identity_coord=ref_q, adjust=_check_proj("w13"))
        w2_rungs, w2_deltas, w2_obs = _fit_group(entry["w2_controls"], "w2", identity_coord=ref_q, adjust=_check_proj("w2"))
        w13_map = {row["rung"]: row["delta_ticks"] for row in w13_deltas}
        w2_map = {row["rung"]: row["delta_ticks"] for row in w2_deltas}

        def _adjust_class(k, raw_ticks, profiles):
            if profiles is None:
                return raw_ticks, {}
            require(len(set(profiles)) == k, f"routed fit class_count[{k}] arm has {len(set(profiles))} distinct classes")
            require(all(g in w13_map and d in w2_map for g, d in profiles),
                    f"routed fit class_count[{k}] arm uses uncovered rungs")
            control_profiles.add(profiles)
            proj_delta = round(Fraction(
                sum(w * (w13_map[g] + w2_map[d]) for (g, d), w in zip(profiles, weights, strict=True)),
                total_weight,
            ))
            extra = {"q": [v for pair in profiles for v in pair], "projection_delta_ticks": proj_delta}
            return raw_ticks - proj_delta, extra

        raw_class = entry["class_controls"]
        require(isinstance(raw_class, dict), "routed fit class_controls must be an object")
        class_keys = sorted(_parse_pos_int_key(k, "class_count") for k in raw_class)
        identity_k = 1 if (not class_keys or class_keys[0] == 1) and uniform is not False else None
        class_ks, class_deltas, class_obs = _fit_group(
            raw_class, "class_count", identity_coord=identity_k, adjust=_adjust_class,
        )
        require(class_ks == list(range(class_ks[0], class_ks[-1] + 1)),
                "routed fit class_controls must cover a contiguous class-count range")

        raw_held = entry["held_out"]
        require(isinstance(raw_held, list) and raw_held, "routed fit requires held_out verification trials")
        held_trials, seen_held, held_pin_shas = [], set(), set()
        for trial in raw_held:
            require(isinstance(trial, dict) and set(trial) <= {"stratum", "q", "measurement", "lane"}
                    and {"stratum", "q", "measurement"} <= set(trial),
                    "invalid routed fit held_out entry")
            t_lane = trial.get("lane", lane)
            require(t_lane == lane, "routed fit held_out lane differs from model lane")
            stratum, q = trial["stratum"], trial["q"]
            require(isinstance(stratum, str) and stratum and isinstance(q, list)
                    and len(q) == 2 * len(weights) and all(type(v) is int and v > 0 for v in q),
                    "invalid routed fit held_out stratum or expert tuple")
            trial_profiles = tuple(zip(q[::2], q[1::2], strict=True))
            require(trial_profiles not in control_profiles, "routed fit held_out tuple duplicates a control arm")
            require((stratum, tuple(q)) not in seen_held, "duplicate routed fit held_out trial")
            seen_held.add((stratum, tuple(q)))
            h_pairs, h_profiles, h_refs = _read_paired_ab_ms(trial["measurement"], fit_base, **read_kw)
            _record_audit(h_refs, trial["measurement"])
            h_shas = {(t["sha256"], c["sha256"]) for t, c in h_refs}
            require(h_shas.isdisjoint(control_pin_shas), "routed fit held_out measurement reuses a control arm")
            require(h_shas.isdisjoint(held_pin_shas), "routed fit held_out measurement reuses another held-out trial")
            held_pin_shas |= h_shas
            if h_profiles is not None:
                require([v for pair in h_profiles for v in pair] == q,
                        "routed fit held_out census rungs differ from declared q")
            _, interval, band = _paired_tick_summary(h_pairs, ticks_per_ms=ticks_per_ms, min_ticks=min_ticks)
            held_trials.append({
                "stratum": stratum, "q": q, "lane": list(lane),
                "observed_interval_ticks": interval, "aa_band_ticks": band, "aa_evidence": evidence_key,
            })

        model_doc = {
            "kind": "routed_class_additive_v1",
            "predicate": "executed_lane_and_routed_classes_v1",
            "operator": op_key,
            "phase": phase,
            "lane": list(lane),
            "reference_q256": ref_q,
            "reference_ticks": ref_ticks,
            "covered_w13_rungs": w13_rungs,
            "covered_w2_rungs": w2_rungs,
            "class_count_bounds": [class_ks[0], class_ks[-1]],
            "routing_histogram": weights,
            "w13_deltas": w13_deltas,
            "w2_deltas": w2_deltas,
            "class_overhead_ticks": class_deltas,
            "held_out": held_trials,
            "evidence": evidence_key,
        }
        control_captures.append({
            "operator": op_key, "phase": phase, "lane": list(lane),
            "reference_q256": ref_q, "reference_ticks": ref_ticks,
            "observations": [*w13_obs, *w2_obs, *class_obs],
        })
        held_out_captures.append({
            "operator": op_key, "phase": phase, "kind": "routed_class_additive_v1",
            "lane": list(lane), "trials": held_trials,
        })
        fitted_models.append(model_doc)

    evidence_doc = {"routed_controls": control_captures, "held_out": held_out_captures}
    stub = {evidence_key: object()}
    for model_doc in fitted_models:
        parsed_model = RoutedClassAdditiveModel.parse(model_doc, scope, stub)
        parsed_model.verify_controls(evidence_doc, scope)
    fitted_models.sort(key=lambda m: (m["operator"], m["phase"], m["lane"]))
    return fitted_models, {evidence_key: evidence_doc}


def compiled_decode_phase_names(graph_mode, phase_shapes):
    """Return single-token decode phase names (M == batch_size) under full_replay CUDA graphs."""
    if graph_mode != "full_replay":
        return frozenset()
    return frozenset(p for p, s in phase_shapes.items() if s["M"] == s["batch_size"])


def _trial_spans(row, compiled):
    """Validate both sides of one rank trial and return the modules for each event span."""
    require(row.keys() == {"phase", "rep", "order", "A", "B"} and type(row["rep"]) is int and row["rep"] >= 0,
            "invalid trial order or repetition")
    order = row["order"]
    spans = {"isolated": set(order)}
    if not compiled:
        spans.update(joined=set(order[1:]), left=set(order[:-1]), right=set(order[1:]))
    fields = spans.keys() | ({"whole", "graph_replays"} if compiled else {"whole"})
    for value in (row["A"], row["B"]):
        require(isinstance(value, dict) and value.keys() == fields and _duration_ms(value["whole"])
                and (not compiled or exact_json_equals(value["graph_replays"], 1))
                and all(isinstance(value[key], dict) and value[key].keys() == modules
                        and all(map(_duration_ms, value[key].values())) for key, modules in spans.items()),
                "invalid compiled CUDA graph event draw" if compiled else "invalid CUDA event draw")
    return spans


def slowest_rank_trials(rank_trials, *, compiled_decode_phases=frozenset()):
    """Take the slowest measured rank for each synchronous event span."""
    combined = []
    for ranks in zip(*rank_trials, strict=True):
        draw = dict(ranks[0])
        compiled = draw.get("phase") in compiled_decode_phases
        spans = _trial_spans(draw, compiled)
        for row in ranks[1:]:
            _trial_spans(row, compiled)
            require(all(row[key] == draw[key] for key in ("phase", "rep", "order")), "different trial order across ranks")
        for side in ("A", "B"):
            values = [row[side] for row in ranks]
            draw[side] = {key: {m: max(v[key][m] for v in values) for m in values[0][key]} for key in spans}
            draw[side]["whole"] = max(v["whole"] for v in values)
            if compiled:
                draw[side]["graph_replays"] = 1
        combined.append(draw)
    return combined


def ep_arm_evidence(plan, rows, producer, manifest, combined):
    """Rebuild the admission values from the rank evidence at join and report time."""
    require_expert_ranks(plan, rows)
    if (fit := manifest.get("totals", {}).get("per_rank")) is not None:
        require_campaign_fit_ranks(plan, producer_fit(fit, plan, producer))
    frames = producer.get("rank_frames", [])
    require(len(frames) == len(rows), "incomplete EP rank frames")
    require(exact_json_equals(producer.get("parallelism"), producer_parallelism(plan, frames)),
            "different EP producer inventory")
    modules = manifest["modules"]
    resident, peaks, fixed, workers = [], [], [], []
    for rank, (row, local) in enumerate(zip(rows, frames, strict=True)):
        runtime = row["runtime"]
        require(campaign_rank_count(plan, runtime, row, row["measurement"]) == len(rows)
                and exact_json_equals(runtime, rows[0]["runtime"])
                and exact_json_equals(row["measurement"], rows[0]["measurement"])
                and exact_json_equals(row.get("rank"), rank) and exact_json_equals(runtime.get("tp"), row["tp_size"])
                and exact_json_equals(runtime.get("ep_size"), row["ep_size"])
                and exact_json_equals(runtime.get("ep"), row["ep_size"])
                and exact_json_equals(runtime.get("world_size"), len(rows))
                and row.get("graph_mode") == runtime.get("graph_mode", "none"), "different EP runtime")
        require(all(exact_json_equals(op["rank"], rank) for op in row["operators"].values())
                and all(exact_json_equals(b["rank"], rank) for b in row["backings"]), "different EP backing rank")
        routed = {m for op in row["operators"].values() if op["structure"] == "routed_moe" for m in op["modules"]}
        require(routed == plan["stacks"].keys(), "unattested expert owner")
        stock = f"rank{rank}/stock" if rank else "stock"
        owners = {key: set(op["modules"]) for key, op in row["operators"].items()}
        require(set.union(*owners.values()) <= local.keys(), "missing EP module frames")
        owners[stock] = set(row["fixed_modules"])
        module_bytes = Counter()
        for backing in row["backings"]:
            require(all(o["module"] in owners.get(o["operator"], ()) for o in backing["owners"]),
                    "unattested EP module owner")
            for name in {o["module"] for o in backing["owners"]}:
                module_bytes[name] += backing["byte_count"]
        require(set.union(*owners.values()) == module_bytes.keys(), "missing EP module storage")
        for module, ids in row["local_expert_ids"].items():
            roles = modules[plan["stacks"][module]["source"]]["roles"]
            wires = {role["wire"] for role in roles if role["expert"] in ids}
            require(all(type(role["expert"]) is int for role in roles)
                    and {role["expert"] for role in roles} == set(row["global_expert_order"][module])
                    and wires.isdisjoint(role["wire"] for role in roles if role["expert"] not in ids)
                    and local.get(module, {}).keys() == wires, "unattested expert frame")
        require(row["rank_frames_sha256"] == codec.sha256(local)
                and exact_json_equals(row["rank_wire_bytes"], {
                    m: sum(f["bytes"] for f in table.values()) for m, table in local.items()})
                and all(table and all(type(f["bytes"]) is int and f["bytes"] > 0 for f in table.values())
                        for table in local.values()), "different EP frame bytes")
        size, peak = row["resident_cuda_bytes"], row.get("peak_memory_bytes")
        require(type(peak) is int and type(size) is int and peak >= size > 0, "invalid EP peak memory")
        if "collective_bytes" in row:
            require(type(row["collective_bytes"]) is int and row["collective_bytes"] >= 0, "invalid EP traffic")
        workers.append(dict(resident_module_bytes=dict(module_bytes), **{k: row[k] for k in (
            "world_rank", "tp_rank", "ep_rank", "host", "local_expert_map_sha256", "rank_wire_bytes",
            "graph_mode", "collective_bytes") if k in row}))
        resident.append(size)
        peaks.append(peak)
        fixed.append(sum(b["byte_count"] for b in row["backings"] if any(
            o["module"] in row["fixed_modules"] or o["module"] in plan.get("fixed_members", {})
            for o in b["owners"])))
    return dict(workers=workers, resident_by_rank=resident, fixed_resident=fixed, peak_memory_by_rank=peaks,
                max_resident_bytes=max(resident), peak_memory_bytes=max(peaks),
                paired_ms=[dict(phase=r["phase"], rep=r["rep"], A=r["A"]["whole"], B=r["B"]["whole"])
                           for r in combined])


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


def _affine_record(cell, anchors, request):
    from .pact_stage2_affine import AffineLatency

    tolerance = {k: request[k] for k in ("abs_tol_ms", "rel_tol", "ci_scale")}
    fit = AffineLatency.fit(cell, anchors.values(), **tolerance)
    return dict(cell=cell, anchors=anchors, tolerance=tolerance, **fit.residuals())


def assemble_stage2(spec, base, output):
    evidence = {}
    affine = [(request, {}) for request in spec.get("affine_latency", ())]
    def copy(key, ref, root=base):
        raw = pin(root, ref).path.read_bytes()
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
    from .pact_campaign_io import require_trace_pair, trace_pins
    traces = trace_pins(spec)
    for key in ("fit_ids", "gate_ids", "routing_traces", *traces):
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
        populations[split] = ids
    windows = Stage2TokenWindows(populations, token_ids_int32_sha256)
    require_trace_pair(spec, base, plan=plan, **populations)
    check_source_spans(populations, spans)
    coordinates, synchronous = windows.coordinates, {}
    ranks = range(campaign_rank_count(plan, topo, spec))
    ep_arms = {}
    observed_binaries = {str(r): {} for r in ranks}
    censuses = defaultdict(list)
    boundaries, checkpoints = defaultdict(list), defaultdict(lambda:defaultdict(list))
    group_geometry = {}
    runtime, phases, prime, order, phase_shapes = None,None,None,None,None
    assignments = {"fit":set(), "gate":set()}
    stored_blobs = {}
    if "catalog" in spec:
        catalog = campaign_json(copy("producer_catalog", spec["catalog"]))
        require(catalog["plan_inputs"]["sha256"] == spec["plan_inputs"]["sha256"],
                "producer catalog belongs to a different plan")
        for fmt, units in catalog["catalog"].items():
            for unit in units:
                for row in catalog_roles(catalog["catalog"], fmt, unit):
                    bind_stored_blob(stored_blobs, row)
    for arm, records in spec["arms"].items():
        campaign_label(arm)
        require(len(records["census"]) == len(records["trials"]) == len(ranks), "incomplete rank roster")
        manifest = copy(f"manifest/{arm}",records["manifest"])
        if "catalog" in spec:
            from .pact_campaign_plan import deployed, dispatched_modules
            modules, _ = deployed(plan, topo, campaign_json(manifest))
            for info in dispatched_modules(plan, modules).values():
                for unit, role in zip(info["member_order"], info["source_roles"], strict=True):
                    parts = catalog_roles(catalog["catalog"], info["role_formats"][unit], unit)
                    require(role_digest([p["blob_sha256"] for p in parts]) == role["cached_blob_sha256"],
                            f"{unit}: Stage 2 manifest differs from producer catalog")
        producer = campaign_json(copy(f"export/{arm}", records["export_binding"])) if "export_binding" in records else {}
        if "stored_blobs" in producer:
            require("catalog" in spec, "export stored_blobs require the producer catalog")
            require_stored_blobs(producer, stored_blobs)
        rank_trials = []
        placements = []
        affine_rank_ops = []
        arm_inputs = None
        arm_launches = None
        for r in ranks:
            suffix = f"/rank-{r}" if len(ranks)>1 else ""
            census = campaign_json(copy(f"census/{arm}{suffix}",records["census"][r]))
            trials = campaign_json(copy(f"trials/{arm}{suffix}",records["trials"][r]))
            require(trials["census_sha256"] == records["census"][r]["sha256"], "trial census differs")
            if len(ranks) > 1 or "export_binding_sha256" in census or "stored_blobs" in producer:
                require("export_binding" in records and census.get("export_binding_sha256") == records["export_binding"]["sha256"],
                        "census differs from export binding")
                if r == 0:
                    require(producer["manifest_sha256"] == records["manifest"]["sha256"]
                            and producer["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"]
                            and producer["source_files_sha256"] == spec["source_files"]["sha256"]
                            and (len(ranks) == 1 or len(producer["rank_frames"]) == len(ranks)), "different producer rank manifest")
            if len(ranks) > 1:
                expected = {m:sum(f["bytes"] for f in table.values()) for m,table in producer["rank_frames"][r].items()}
                require(census["rank_frames_sha256"] == codec.sha256(producer["rank_frames"][r])
                        and exact_json_equals(census["rank_wire_bytes"], expected), "rank wire differs from producer manifest")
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
            split = stage2_split(layout)
            require(inputs["split"] == split and inputs["ids_sha256"] == evidence[split+"_ids"]["sha256"]
                    and inputs["source_files_sha256"] == spec["source_files"]["sha256"]
                    and inputs["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"]
                    and inputs["routing_sha256"] == (evidence["routing_traces"]["sha256"] if "routing_traces" in evidence else None),
                    "different arm calibration or topology")
            require(recorded_trace_digests(inputs) == trace_digests(spec), "Stage 2 arm differs on trace pair")
            require(exact_json_equals((arm, r, records["manifest"]["sha256"]),
                                      (census["arm"], census["rank"], census["checkpoint_manifest_sha256"]))
                    and (runtime is None or exact_json_equals(runtime, census["runtime"]))
                    and prime in (None, census["isolated_stream_prime_cycles"]), "different arm runtime")
            runtime,prime = census["runtime"],census["isolated_stream_prime_cycles"]
            for filename, digest in validate_native_extensions(census.get("native_extensions")).items():
                observed_binaries[str(r)].setdefault(filename, set()).add(digest)
            require(exact_json_equals(runtime["tp"], plan["tensor_parallel"])
                    and campaign_rank_count(plan, runtime, census, inputs) == len(ranks), "measured world size differs from topology")
            require(_matches_prime(prime, trials) and exact_json_equals(trials["measurement"], inputs),
                    "different trial calibration or stream prime")
            phase_shapes = windows.add(split, inputs["phases"])
            phases = tuple(inputs["phases"])
            censuses[r].append(census)
            rank_trials.append(trials["rows"])
            placements.append(census.get("isolated_cpu_placement", []))
            require(arm_inputs in (None, inputs), "different trials across ranks")
            arm_inputs = inputs
            by_name = {op["modules"][0]:op for op in census["operators"].values()}
            if affine:
                affine_rank_ops.append(by_name)
            for name, op in by_name.items():
                if name in blocks:
                    group = require_group_name(blocks[name], name)
                    geom = (op["structure"], tuple(op["role_rows"]), op["columns"])
                    require(group_geometry.setdefault((r, group), geom) == geom,
                            f"topology group_name {group!r} pools heterogeneous operator geometry at {name}")
            launches = {name: (op["family"], op["launches"], op.get("reference_scale_group_k"),
                               op.get("default_scale_group_k")) for name, op in by_name.items()}
            require(arm_launches in (None, launches), "different native launches across ranks")
            arm_launches = launches
        graph_mode = runtime.get("graph_mode", "none")
        compiled_decode_phases = compiled_decode_phase_names(graph_mode, phase_shapes)
        combined = slowest_rank_trials(rank_trials, compiled_decode_phases=compiled_decode_phases)
        if plan.get("expert_parallel", 1) > 1:
            ep_arms[arm] = ep_arm_evidence(plan, [censuses[r][-1] for r in ranks], producer,
                                           campaign_json(manifest), combined)
        variable = {k: op for k, op in by_name.items() if k in blocks}
        families = tuple(sorted({op["family"] for op in by_name.values()}))
        trace = combined[0]["order"]
        require(set(trace) == variable.keys() and placement_layout([variable[m]["family"] for m in trace]) == layout,
                "placement layout differs from the measured operator order")
        identity = tuple((m, by_name[m]["family"], by_name[m]["reference_rungs"], by_name[m].get("activation_contract"),
                          *([by_name[m]["reference_scale_group_k"]] if "reference_scale_group_k" in by_name[m] else ())) for m in trace)
        assignments[split].add(codec.sha256(identity))
        require(assignments["fit"].isdisjoint(assignments["gate"]), "held-out assignment duplicates fit")
        for phase in phases:
            rows = _phase_trials(combined, phase, inputs["reps"])
            synchronous.setdefault(arm,{})[phase] = {
                name:mean(draw[side]["isolated"][name] for draw in rows for side in ("A","B")) for name in rows[0]["order"]}
            for request, observations in affine:
                from .pact_stage2_affine import affine_observation, arm_cell, uniform_arm
                module = request["module"]
                op = by_name.get(module)
                if (phase == request["phase"] and layout == "uniform" and op and op["family"] == request["family"]
                        and op["activation_contract"] == request["activation_contract"] and uniform_arm(op)):
                    cell, anchor = affine_observation(request, op, rows, layout, records["trials"],
                                                      synchronous[arm][phase][module])
                    observations[arm] = cell, anchor, placements, all(
                        arm_cell(module, phase, ops[module]) == cell
                        and ops[module]["reference_rungs"] == op["reference_rungs"]
                        and ops[module].get("reference_scale_group_k") == op.get("reference_scale_group_k")
                        for ops in affine_rank_ops)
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
    if ep_arms:
        protocol_doc["parallelism"] = dict(tp_size=plan["tensor_parallel"], ep_size=plan["expert_parallel"],
                                           world_size=len(ranks), arms=ep_arms)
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
    if ep_arms:
        campaign_rank_count(plan, expected)
        require(exact_json_equals(expected.get("ep", plan["expert_parallel"]), plan["expert_parallel"]),
                "requested ep differs from plan")
        # The closed commingling schema calls the number of storage owners tensor_parallel.
        expected = {k: v for k, v in expected.items()
                    if k not in ("tensor_parallel", "expert_parallel", "tp_size", "ep", "ep_size", "world_size")}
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
    mixed_capture = any(len(set(op["reference_rungs"])) > 1 or len(set(op.get("reference_scale_group_k", ()))) > 1
                        for op in operators.values())
    ticks_per_ms = 1_000_000
    if mixed_specs or mixed_capture:
        rows = _whole_tuple_observations(censuses, synchronous, operators, ticks_per_ms)
        evidence["measured_whole_tuple"] = write(output, "measured-tuples.json", codec.encoded(rows))
    require(parsed.tensor_parallel == 1 or not (mixed_specs or mixed_capture or spec.get("fused_models") or spec.get("routed_class_fit"))
            or "catalog" in spec, "mixed TP prices require the producer catalog")
    if affine:
        verified = []
        for request, observations in affine:
            from .pact_cpu_placement import require_single_l3
            seeds = request["arms"]
            require(len(set(seeds)) == len(seeds) >= 3 and set(seeds) <= observations.keys(),
                    "affine latency requires three distinct measured uniform arms")
            cell = observations[seeds[0]][0]
            require(all(observations[arm][0] == cell for arm in seeds), "affine arms change launch or geometry")
            rates = [observations[arm][1]["q256"] for arm in seeds]
            anchors = {}
            for arm, (measured_cell, anchor, placements, same_ranks) in observations.items():
                if measured_cell == cell and min(rates) <= anchor["q256"] <= max(rates):
                    require(same_ranks, "affine arms change launch or geometry across ranks")
                    for rank_placement in placements:
                        require_single_l3(rank_placement)
                    anchors[arm] = anchor
            cell = dict(cell, scope_sha256=parsed.digest())
            verified.append(_affine_record(cell, anchors, request))
        evidence["affine_latency"] = write(output, "affine_latency.json", codec.encoded(verified))
    raw_models = spec.get("fused_models", [])
    require(isinstance(raw_models, list), "fused_models must be a list")
    models = list(raw_models)
    for key, ref in spec.get("fused_evidence", {}).items():
        require(key not in evidence and key not in _RESERVED_FIT_EVIDENCE
                and key == campaign_label(key), "duplicate fused model evidence")
        copy(key, ref)
    if "routed_class_fit" in spec:
        audit_pins = []
        fitted_models, fitted_evidence = fit_routed_class_models(
            spec["routed_class_fit"], base, scope=parsed, ticks_per_ms=ticks_per_ms,
            require_pinned_arms=True,
            expected_measurement={
                **trace_digests(spec),
                "source_files_sha256": spec["source_files"]["sha256"],
                "ids_sha256": evidence["fit_ids"]["sha256"],
                "route_capture_sha256": evidence.get("route_capture", {}).get("sha256"),
                "source_token_spans_sha256": evidence.get("source_token_spans", {}).get("sha256"),
                "phases": coordinates["fit"],
            },
            expected_runtime=runtime, expected_binaries=binaries, expected_prime=prime,
            expected_manifests={arm: records["manifest"]["sha256"] for arm, records in spec["arms"].items()},
            audit_pins=audit_pins,
        )
        existing_keys = {(m.get("operator"), m.get("phase"), tuple(m.get("lane", ()))) for m in models if isinstance(m, dict)}
        fit_key, = fitted_evidence.keys()
        for key, doc in fitted_evidence.items():
            require(key not in evidence and key not in _RESERVED_FIT_EVIDENCE
                    and key == campaign_label(key), "duplicate fused model evidence")
            evidence[key] = write(output, f"{key}.json", codec.encoded(doc))
        seen_audit = set()
        for pin_root, kind, ref in audit_pins:
            if ep_arms and kind in ("census", "trials"):
                require(any(p["sha256"] == ref["sha256"] for arm in spec["arms"].values() for p in arm[kind]),
                        "routed fit lacks attested EP worker evidence")
            dedup = (kind, ref["sha256"])
            if dedup in seen_audit:
                continue
            seen_audit.add(dedup)
            akey = f"{fit_key}/{kind}" if kind == "spec" else f"{fit_key}/{kind}/{ref['sha256'][:16]}"
            require(akey not in evidence, f"duplicate routed fit audit evidence {akey}")
            copy(akey, ref, pin_root)
        if ("spec", spec["routed_class_fit"].get("sha256")) not in seen_audit and not isinstance(spec["routed_class_fit"].get("path"), str):
            evidence[f"{fit_key}/spec"] = write(output, f"{fit_key}/spec.json", codec.encoded(spec["routed_class_fit"]))
        for m in fitted_models:
            mkey = (m["operator"], m["phase"], tuple(m["lane"]))
            require(mkey not in existing_keys, f"duplicate fitted routed_class_additive_v1 model {mkey}")
            existing_keys.add(mkey)
            models.append(m)
    require(models or not parsed.required_fused_strata, "missing fused timing models")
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
