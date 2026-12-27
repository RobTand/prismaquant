"""Promote served arms and select a measured PACT frontier."""
from collections import Counter
from contextlib import chdir
from math import exp, fsum, isclose, log
from pathlib import Path

from .commingling_receipt import ComminglingScope
from .digests import DIRECT_ASCII_INDENT2_LAX, DIRECT_ASCII_STRICT as codec
from .footprint import assignment_serialization_sha256
from .on_policy_verify import completion_scope, window_weights
from .pact_v2_promotion import PACT_V2_PAYLOAD_BPP_SCOPE, admit_served_pact_v2_proposal, build_validated_frontier_row
from .select_validated_frontier import main as select_frontier, parse_tail_eta


def verify_workload_dispatch(served, artifact, gate, expected, rank_operators, window_count, *, frames_sha256,
                             head=None, token_count=None, scope=None, launches=None, image=None, table=None, plan=None):
    from .pact_campaign_gold import kl_dispatch_counts
    from .pact_campaign_io import require

    coverage = artifact.get("workload_dispatch")
    require((coverage or {}).get("frames_sha256") == frames_sha256,
            "served roles or activation scales differ from priced wires")
    wanted = dict(gate_ids_sha256=gate, manifest_sha256=artifact["manifest"]["sha256"],
                  frames_sha256=frames_sha256, phases=expected)
    native = (len(expected) + window_count) * sum(map(len, rank_operators))
    if head:
        windows = (coverage or {}).get("kl_head", [])
        require(len(windows) == window_count, "incomplete KL head windows")
        for ranks in windows:
            observed, _ = kl_dispatch_counts(ranks, head, token_count, scope, launches, plan=plan, image=image, table=table)
            native += observed
        wanted["kl_head"] = windows
    require(coverage == wanted
            and served.get("workload_dispatch_sha256") == codec.sha256(coverage)
            and served["native_dispatches"] == native,
            "incomplete or different served workload coverage")


def uniform_control_standing(served_formats, allowed_formats, *, historical, name):
    from .pact_campaign_io import require
    require(len(served_formats) == 1 or historical, f"{name}: mixed reference requires served PACT promotion")
    excluded = allowed_formats is not None and not served_formats <= set(allowed_formats)
    return {"comparison_only": True} if len(served_formats) != 1 or excluded else {}


def unit_structures(operators, members, embedding=None):
    """Map each priced unit to its operator structure; one unit never spans dense and routed operators."""
    from .pact_campaign_io import require
    roles = {}
    for op in operators.values():
        for module in op.modules:
            for unit in members.get(module, ()):
                require(roles.setdefault(unit, op.structure) == op.structure,
                        f"unit {unit} is claimed by operators of conflicting structures")
    if embedding and "formats" in embedding:
        # Uniform controls serialize the same dense weight recipe as plan_embedding.
        roles[embedding["owner"]] = "dense"
    return roles


def held_out_metrics(metrics, weights, scope, name, *, student=True):
    """Recompute a record's held-out metrics from its per-window values, each window weighted by ``weights``
    (``window_weights``): the NLL metrics of every record and the KL metrics of a student. On a completion-masked gate
    (``scope``) the prompt diagnostics also add up, ``all * T == completion * C + prompt * P`` in NLL and in KL."""
    from .kl_measurement import summarize_per_sequence_kl
    from .pact_campaign_gold import weighted_kl_stderr
    from .pact_campaign_io import require

    weighted = lambda values: fsum(v * c for v, c in zip(values, weights, strict=True)) / sum(weights)  # noqa: E731
    nll = metrics["nll_per_sample"]
    require(isinstance(nll, list) and len(nll) == len(weights) and isclose(metrics["ppl"], exp(weighted(nll)), rel_tol=1e-12),
            f"{name}: inconsistent held-out sequence NLL")
    completion, prompt = (scope["completion_token_count"], scope["prompt_token_count"]) if scope else (0, 0)
    require(scope is None or (metrics["prompt_nll_mean"] is None) == (prompt == 0) and isclose(
        log(metrics["all_token_ppl"]) * (completion + prompt), log(metrics["ppl"]) * completion
        + (metrics["prompt_nll_mean"] or 0.) * prompt, rel_tol=1e-12, abs_tol=1e-12), f"{name}: inconsistent completion and prompt NLL")
    if not student:
        return
    samples = metrics["kl_per_sample"]
    tails, kl_mean = summarize_per_sequence_kl(samples), weighted(samples)
    derived = dict(kl_mean=kl_mean, kl_stderr=weighted_kl_stderr(samples, weights, kl_mean),
                   **{k: tails[k] for k in ("kl_p95", "kl_p99", "kl_max")})
    require(len(samples) == len(weights) and all(s >= 0 for s in samples)
            and all(isclose(metrics[k], v, rel_tol=1e-12, abs_tol=1e-12) for k,v in derived.items()),
            f"{name}: inconsistent held-out sequence metrics")
    if scope is not None:
        every, part = metrics["all_token_kl_mean"] * (completion + prompt), (metrics["prompt_kl_mean"] or 0.) * prompt
        share = metrics["prompt_share_of_kl"]
        require((metrics["prompt_kl_mean"] is None) == (prompt == 0) and min(every, part) >= 0 and 0. <= share <= 1.
                and (every > 0 or share == 0.) and isclose(every, metrics["kl_mean"] * completion + part, rel_tol=1e-12, abs_tol=1e-12)
                and isclose(share * every, part, rel_tol=1e-12, abs_tol=1e-12),
                f"{name}: inconsistent completion and prompt KL diagnostics")


def _read_arm(record):
    """One frozen arm and its resident census, or the exception that the census must raise at its own check."""
    from .pact_campaign_io import pin, read_pin

    base, ref = record
    arm = read_pin(base, ref)
    try:
        census = read_pin(pin(base, ref).path.parent, arm["resident"])
    except Exception as error:
        return arm, error
    return arm, census


def select(spec, base, output, *, frontier_base=None, replay_recipe=None):
    from .pact_stage2_affine import read_ahead
    from .pqx_runtime import PIN
    from .pact_campaign_gold import campaign_export_metadata, matches_serving_scope, payload_accounting, serving_ranks, verify_teacher
    from .pact_campaign_io import campaign_json, campaign_label, pin, read_pin, read_tensors, require, receipt_trace_digests, recorded_trace_digests, write

    from .pact_campaign_io import (
        recorded_wave2c, recorded_wave2c_runtime, require_campaign_runtime, require_plan_serving_image, require_spark_host,
    )
    if spec.get("fill_control") is not None:
        require_spark_host()
    historical = recorded_wave2c(replay_recipe) and {k:v for k,v in spec.items() if k not in ("prices", "frontier_summary")} == (
        replay_recipe["select"] | {"scope":replay_recipe["scope"]})
    tail_eta = parse_tail_eta(spec.get("tail_eta", "auto"))
    scope = ComminglingScope.parse(read_pin(base, spec["scope"]))
    require(scope.serve_mode == "resident", "selection requires a resident Stage 2 scope")
    # A tiered campaign checks each arm against its own tier's prices and frontier. One tier is the key None.
    default, arm_tiers = spec.get("default_tier"), spec.get("arm_tiers", {})
    sources = spec.get("tier_sources", {None: spec})
    require(sources[default]["prices"] == spec["prices"] and sources[default]["frontier_summary"] == spec["frontier_summary"],
            "selection prices differ from the default tier")
    tiers = {}
    tier_base = frontier_base or base
    pairs = ([source["frontier_summary"], source["prices"]] for source in sources.values())
    with read_ahead(lambda ref: read_pin(tier_base, ref), pairs) as takes:
        for (tier, source), take in zip(sources.items(), takes):
            tier_solved, tier_priced = take(0), take(1)
            require(tier_priced["scope_digest"] == scope.digest()
                    and tier_priced["schedule"]["sha256"] == tier_solved["inputs"]["schedule"]["sha256"], "different price schedule")
            tiers[tier] = tier_priced, tier_solved, pin(tier_base, source["frontier_summary"]).path.parent
    priced, solved, stage3 = tiers[default]
    bound_inputs = ("receipt", "plan_inputs", "topology", "image", "runtime")
    require(all(p["members"] == priced["members"] and all(p["inputs"].get(k) == priced["inputs"].get(k) for k in bound_inputs)
                for p, _, _ in tiers.values()), "tiers differ in receipt, plan, topology, runtime or members")
    inputs = priced["inputs"]
    receipt_ref = inputs["receipt"]
    price_root = Path(priced["input_directory"])
    image = inputs["image"]
    recorded = recorded_wave2c_runtime(replay_recipe) if historical else None
    if historical:
        require((image, scope.contract_sha256) == (replay_recipe["price"]["image"], recorded[1]),
                "different recorded runtime image or contract")
    table, _, contract, image = require_campaign_runtime(
        recorded[0] if historical else PIN["commit"], scope.contract_sha256, scope.serving_source_sha256,
        scope.runtime_image_digest, image=image, recorded_runtime=recorded)
    plan = {} if historical else read_pin(price_root, inputs["plan_inputs"])
    if not historical:
        require(inputs["plan_inputs"]["sha256"] == scope.profile_sha256
                and plan["topology_sha256"] == inputs["topology"]["sha256"], "workload plan differs from scope")
        serving_ranks(scope, plan)
        require_plan_serving_image(plan, image, contract=contract)
    receipt_root = pin(price_root, receipt_ref).path.parent
    evidence = read_pin(price_root, receipt_ref)["evidence"]
    binding = receipt_trace_digests(spec, base, evidence, receipt_root, plan)
    teacher = read_pin(base, spec["teacher"])
    teacher_sha = teacher["metrics"]["teacher_logits_sha256"]
    gate = teacher["metrics"]["gate_ids_sha256"]
    require(recorded_trace_digests(teacher["metrics"]) == binding and gate == evidence["gate_ids"]["sha256"],
            "teacher differs from the selected traces")
    protocol = None
    if not historical:
        require(evidence["protocol"]["sha256"] == scope.protocol_sha256, "workload inputs differ from scope")
        protocol = read_pin(receipt_root, evidence["protocol"])
    gate_tensors = read_tensors(receipt_root, evidence["gate_ids"])
    gate_ids = gate_tensors["input_ids"]
    gate_scope = completion_scope(gate_ids, gate_tensors.get("completion_mask"))
    held_out_metrics(teacher["metrics"], window_weights(teacher["metrics"], gate_scope, "teacher"), gate_scope, "teacher",
                     student=False)
    # The arm and its pinned teacher_logits.json index, against this scope, as each Stage 4 student checks them.
    verify_teacher(teacher, read_pin(pin(base, spec["teacher"]).path.parent, teacher["teacher_logits"]), scope, gate,
                   gate_ids.tolist(), plan=plan, spec=evidence | {"receipt": receipt_ref}, protocol=protocol)
    emb = plan.get("embedding", {})
    roles = unit_structures(scope.operators, priced["members"], emb)
    rows, arms = {}, {}
    controls = []
    promoted = 0
    with read_ahead(_read_arm, ([(base, ref)] for ref in spec["arms"])) as arm_takes:
        for ref, take in zip(spec["arms"], arm_takes):
            arm, census = take(0)
            arm_dir = pin(base, ref).path.parent
            name = campaign_label(arm["arm_name"])
            require(name not in rows and arm["verdict"] == "pass" and (name in arm_tiers) == (default is not None)
                    and arm_tiers.get(name) in tiers, f"duplicate, failed or untiered arm {name}")
            priced, solved, stage3 = tiers[arm_tiers.get(name)]
            arms[name] = arm
            metrics = arm["metrics"]
            weights = window_weights(metrics, gate_scope, name)
            require(arm["stage2_scope_digest"] == scope.digest()
                    and matches_serving_scope(arm["runtime"], scope, plan or None)
                    and recorded_trace_digests(metrics) == binding
                    and metrics["gate_ids_sha256"] == gate and metrics["teacher_logits_sha256"] == teacher_sha
                    and metrics["kl_tail_domain"] == "sequence" and metrics["kl_max"] == max(metrics["kl_per_sample"])
                    and len(metrics["kl_per_sample"]) == len(weights)
                    and metrics["eval_window_count"] == teacher["metrics"]["eval_window_count"]
                    and arm["native_dispatches"] > 0 and arm["fallback_dispatches"] == 0,
                    f"{name}: runtime, dispatch or held-out sequence KL differs")
            held_out_metrics(metrics, weights, gate_scope, name)
            if isinstance(census, Exception):
                raise census
            unique = set()
            totals = Counter()
            for backing in census["backings"]:
                key = backing["rank"], backing["backing"]
                require(key not in unique and 0 <= key[0] < scope.tensor_parallel and backing["byte_count"] > 0,
                        f"{name}: invalid resident backing {key}")
                unique.add(key)
                totals[key[0]] += backing["byte_count"]
            resident = [totals[rank] for rank in range(scope.tensor_parallel)]
            artifact = arm["artifact"]
            wire, bpp = payload_accounting(plan, priced, artifact["container_bytes"])
            require(arm["resident_bytes"] == census["resident_bytes"] == sum(resident) and all(resident)
                    and arm["resident_delta_bytes"] == census["resident_delta_bytes"] == 0
                    and arm["unmatched_or_missing_native_dispatches"] == 0
                    and artifact["exported_wire_sha256"] == codec.sha256(artifact["wire_digests"])
                    and artifact["wire_bytes"] == wire,
                    f"{name}: resident or wire evidence differs")
            fixed = priced["fixed_frames"]
            require(artifact["quantizable_params"] == priced["quantizable_params"]
                    and all(artifact["container_bytes"].get(m) == size for m, size in fixed.items())
                    and artifact["payload_bpp"] == bpp,
                    f"{name}: quantizable bits-per-parameter basis differs")
            row = {"label": name, "bpp": artifact["payload_bpp"], "kl": metrics["kl_mean"],
                   **{key: metrics[key] for key in ("kl_stderr", "kl_max", "kl_p95", "kl_p99", "ppl")}}
            if not historical:
                row["quantizable_params"] = artifact["quantizable_params"]
            if "plan_inputs" in priced["inputs"]:
                measured = read_pin(arm_dir, arm["assignment"])
                require(measured.keys() == roles.keys() and artifact["assignment_sha256"] == codec.sha256(measured),
                        f"{name}: served assignment differs")
                from .pact_campaign_plan import assignment_tag
                candidates = {m: assignment_tag([measured[u] for u in units]) for m, units in priced["members"].items()}
                if historical:
                    for key, op in scope.operators.items():
                        if op.family == "stock":
                            continue
                        module, = op.modules
                        if module in fixed or candidates[module] == op.candidate(op.reference_rungs[0]):
                            checks = priced["cell_launch_agreement"][key]
                            require(all(checks[p]["agreement"]["agrees"] is True and not checks[p]["problems"] for p in scope.phases),
                                    f"{name}: missing qualified cell for {key}")
                if arm["kind"] == "uniform":
                    require(any(e["format_by_block"] == candidates and e["wire_bytes"] == artifact["wire_bytes"]
                                and e["resident_by_rank"] == resident for e in priced["uniform_endpoints"].values()),
                            f"{name}: control differs from measured uniform endpoint")
                elif historical:
                    require(arm.get("serving_scope"), f"{name}: missing serving scope")
            require(arm["kind"] in ("pact", "uniform"), f"{name}: unknown arm kind")
            served = arm
            if arm["kind"] == "pact":
                replay = arm["replay"]
                require(replay["case"] in solved["cases"], f"{name}: case not in its tier's frontier")
                case = solved["cases"][replay["case"]]
                proposal = case["points"][replay["point_id"]]["proposal"]
                receipt = arm["promotion_receipt"]
                served = read_pin(arm_dir, receipt)
                require(served["live_resident_bytes"] == resident and served["native_dispatches"] == arm["native_dispatches"]
                        and served["runtime_contract_sha256"] == scope.contract_sha256 and served["serve_mode"] == scope.serve_mode
                        and served["scope_digest"] == scope.digest() and served["assignment_sha256"] == artifact["assignment_sha256"],
                        f"{name}: receipt differs from the served arm")
            if not historical:
                from .pact_campaign_gold import dispatch_labels, kl_head_module, workload_evidence, priced_workload, workload_phases
                from .pact_campaign_plan import deployed, dispatched_modules, sidecar_formats
                from .pact_campaign_prices import priced_frame_identities
                from .pact_checkpoint_files import require_priced_alphabets, require_sidecar_frames
                require(served.get("workload_dispatch_sha256"), f"{name}: missing served workload coverage")
                manifest_path = artifact["manifest"]["path"]
                require(Path(manifest_path).name == manifest_path, f"{name}: manifest must be beside the served arm")
                manifest = read_pin(arm_dir, artifact["manifest"])
                modules, measured = deployed(plan, read_pin(price_root, inputs["topology"]), manifest,
                                             unified_memory=priced.get("unified_memory"))
                require(all(info.get("container_bytes") == artifact["container_bytes"].get(m) for m, info in modules.items()
                            if "container_bytes" in info) and codec.sha256(measured) == artifact["assignment_sha256"], f"{name}: workload manifest differs")
                shared = require_priced_alphabets(priced, modules, manifest, digests=artifact["wire_digests"])
                require({k: artifact[k] for k in ("shared_alphabets", "shared_alphabet_bytes") if k in artifact} == shared,
                        f"{name}: served shared alphabets differ")
                from .pact_embedding import module_carry_bytes, verify_lookup_storage
                verify_lookup_storage(plan, measured, census["backings"], priced.get("unified_memory"),
                                      carry_blob_bytes_by_rank=module_carry_bytes(modules.get(emb.get("owner"), {})))
                require_sidecar_frames(priced, {m: modules[m] for m in sidecar_formats(plan, modules)}, artifact["wire_digests"])
                dispatched = dispatched_modules(plan, modules)
                labels = dispatch_labels({m: info["format"] for m, info in dispatched.items()}, scope.tensor_parallel)
                phases = tuple(scope.phases)
                if arm["kind"] == "pact":
                    frontier = read_pin(stage3, case["frontier"])
                    require(frontier["receipt_sha256"] == receipt_ref["sha256"], f"{name}: different workload receipt")
                    phases = workload_phases(frontier, scope)
                head = kl_head_module(modules, plan)
                head_name = head[0] if head else None
                dispatch_scope, launches = priced_workload(scope, priced, modules, labels, table, image, head_name)
                expected = workload_evidence(phases, protocol["gate_phases"], dispatch_scope, dispatched, labels, launches, head=head_name)
                token_count = gate_ids.shape[1] if head else None
                verify_workload_dispatch(served, artifact, gate, expected, labels, metrics["eval_window_count"], head=head,
                                         frames_sha256=codec.sha256(priced_frame_identities(priced, modules)),
                                         token_count=token_count, scope=dispatch_scope, launches=launches, image=image, table=table,
                                         plan=plan)
                if arm["kind"] == "pact":
                    platforms = {record[-1] for phase in expected.values() for rank in phase["ranks"] for record in rank.values()}
                    require(len(platforms) == 1, f"{name}: expected one workload platform")
                    export = campaign_export_metadata(scope, plan=plan, image=image, platform=platforms.pop(),
                                                      modules=modules, assignment=measured, manifest=manifest)
                    require(arm.get("serving_scope") == export["serving_scope"],
                            f"{name}: serving scope differs from the verified workload")
                    require(arm.get("hessian") == export.get("hessian"),
                            f"{name}: Hessian differs from the deployed manifest")
            if arm["kind"] == "uniform":
                assignment = read_pin(arm_dir, arm["assignment"])
                require(assignment.keys() == roles.keys(), f"{name}: control population differs")
                from .pact_campaign_plan import manifest_format
                if historical:
                    ref = artifact["manifest"]
                    evidence_ref = next((v for k,v in evidence.items() if k.startswith("manifest/") and v["sha256"] == ref["sha256"]), None)
                    manifest = read_pin(receipt_root, evidence_ref) if evidence_ref else read_pin(arm_dir, ref)
                uniform = {manifest_format(info)[0] for info in (manifest["modules"] if historical else dispatched).values()}
                require({f for n, f in assignment.items() if n != emb.get("owner")} <= uniform, f"{name}: control differs from served formats")
                row.update(uniform_control_standing(uniform, priced.get("allowed_formats"), historical=historical, name=name))
                digest = assignment_serialization_sha256(assignment)
                require(artifact["assignment_sha256"] == codec.sha256(assignment),
                        f"{name}: control export differs")
                rows[name] = row | {"path": str(pin(arm_dir, arm["assignment"]).path), "assignment_sha256": digest,
                                    "bpp_scope": PACT_V2_PAYLOAD_BPP_SCOPE}
                controls.append(rows[name])
                continue
            path = output / name / "admitted.json"
            path.parent.mkdir(parents=True)
            price_dir = pin(frontier_base or base, sources[arm_tiers.get(name)]["prices"]).path.parent
            schedule = pin(price_dir, priced["schedule"])
            admit_served_pact_v2_proposal(pin(stage3, proposal).path, pin(arm_dir, receipt).path, path,
                proposal_config_sha256=proposal["sha256"], served_validation_receipt_sha256=receipt["sha256"],
                frontier=pin(stage3, case["frontier"]).path, frontier_sha256=case["frontier"]["sha256"],
                schedule=schedule.path, schedule_sha256=schedule.sha256, expected_teacher_sha256=teacher_sha,
                expected_exported_wire_sha256=artifact["exported_wire_sha256"], max_resident_delta_bytes=0,
                hessian=arm.get("hessian"), serving_scope=arm.get("serving_scope"))
            admitted = build_validated_frontier_row(path, label=name, expected_receipt_sha256=receipt["sha256"])
            require(all(admitted.get(key) == value for key, value in row.items()), f"{name}: served metrics differ")
            rows[name] = admitted | {"path": str(path.relative_to(output))}
            promoted += 1
    require(0 < promoted < len(rows), "supply a served PACT point and a measured control")
    write(output, "validation.json", codec.encoded({"results": list(rows.values())}))
    flags = ["--validation-json", "validation.json", "--mode", spec["mode"], "--tail-veto", "kl_max",
             "--output-layer-config", "selected_layer_config.json", "--output-assignment", "selected_assignment.json",
             "--output-summary", "selection.json", "--tail-eta", str(tail_eta)]
    if ack := spec.get("acknowledge_outstanding_uniform_control"):
        flags += ["--acknowledge-outstanding-uniform-control", ack]
    with chdir(output):
        if select_frontier(flags, _campaign_controls=controls, _recorded_wave2c=historical,
                           _campaign_structures=None if historical else roles):
            raise ValueError("frontier selection failed")
    summary_path = output / "selection.json"
    if arm_tiers:  # Packaging reads the prices, frontier and report of the selected arm's tier.
        summary = campaign_json(summary_path.read_bytes())
        summary.update(selected_tier=arm_tiers[summary["selected"]["label"]], arm_tiers={n: arm_tiers[n] for n in rows})
        summary_path.write_text(DIRECT_ASCII_INDENT2_LAX.text(summary) + "\n")
    if historical:
        summary = campaign_json(summary_path.read_bytes())
        for point in (summary["selected"], summary["practical_knee"], *summary["frontier"]):
            for key in ("bpp_scope", "quantizable_bpp", "whole_model_disk_bpp", "whole_model_disk_bpp_reason",
                        "whole_model_resident_bpp", "whole_model_resident_bpp_reason"):
                point.pop(key, None)
        summary_path.write_text(DIRECT_ASCII_INDENT2_LAX.text(summary) + "\n")

    if closure := spec.get("fill_control"):
        from .pact_campaign_control import fill_control

        selected = campaign_json(summary_path.read_bytes())["selected"]["label"]
        fill_control(closure, base, output, selected, arms)
