"""Measure full-vocabulary teacher KL and admit only reconciled vLLM rank censuses."""
from collections import defaultdict
from functools import lru_cache
from math import exp, isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex
from .pact_campaign_io import campaign_json, campaign_label, pin, pinned_snapshot, read_pin, require, write


def kl_head_module(modules, plan):
    from .pact_campaign_plan import is_output_head, local_geometry

    heads = [(name, info) for name, info in modules.items() if is_output_head(info)]
    if heads:
        (name, info), = heads
        return name, dict(info, local_shape=local_geometry(info, plan["rank_shapes"])[1])
    return None


def kl_chunk_rows(token_count):
    return [*(min(16, token_count - 1 - i) for i in range(0, token_count - 1, 16)), 1]


@lru_cache(maxsize=4)
def kl_runtime_eligibility(commit, sha256, image, source, contract_raw):
    from .tessera_runtime_contract import RuntimeContractSnapshot, installed_runtime_snapshot
    from .pact_campaign_io import qualified_image_cells, serving_cell_code

    snapshot = (installed_runtime_snapshot() if contract_raw is None
                else RuntimeContractSnapshot.from_bytes(contract_raw, "PACT serving contract"))
    pin = snapshot.require_exact_pin()
    cells = qualified_image_cells(campaign_json(snapshot.raw), image)
    cell_commit, cell_source = serving_cell_code(cells) if cells else ("", "")
    require((commit, sha256, source or "") == (cell_commit or pin.commit, snapshot.sha256, cell_source),
            "KL head runtime differs from the pinned contract")
    return snapshot.eligibility


def kl_head_cell_matches(table, op, record, m, *, image, execution_mode, serving_source_sha256=None):
    from .lane_eligibility import (
        PINNED_SERVING_SOURCE, LaneEligibilityError, ServingContext, cell_evidence_admits,
        cell_matches_serving_context, cell_rung_launches,
    )

    if type(m) is not int or m < 1 or (execution_mode == "compiled" and op.structure != "routed_moe"):
        return False
    regime = "decode" if m == 1 else "batch"
    rung, = set(op.reference_rungs)
    try:
        context = ServingContext(
            platform=record["platform"], structure=op.structure, residency="resident",
            runtime_image=image, execution_mode=execution_mode,
            activation_contract=op.activation_contract,
        )
    except LaneEligibilityError:
        return False
    if record.get("kind") != "dense":
        return False
    pair = (record["symbol"], record["decoder"])
    for cell in table.cells:
        if (cell.qualification != "device_qualified" or cell.requires_plugin != "tessera"
                or cell.family != op.family or cell.regime != regime or cell.predicates
                or not cell.covers_rate(rung)):
            continue
        if (not cell_matches_serving_context(cell, context,
                                            serving_source_sha256=serving_source_sha256 or PINNED_SERVING_SOURCE)
                or not cell_evidence_admits(cell)[0]):
            continue
        admits, _, launches = cell_rung_launches(cell, rung, table.lanes)
        if admits and pair in launches:
            return True
    return False


def kl_dispatch_counts(ranks, head, token_count, scope, checks, *, image=None, contract_raw=None):
    from .pact_campaign_plan import require_launch_geometry

    expected = {head[0]} if head else set()
    sizes = kl_chunk_rows(token_count)
    degree = scope.tensor_parallel
    require([row["rank"] for row in ranks] == list(range(degree)), "incomplete KL head ranks")
    if head:
        labels = dispatch_labels({head[0]: head[1]["format"]}, degree)
    native = fallback = 0
    for rank, row in enumerate(ranks):
        for chunk, m in zip(row["dispatch"], sizes, strict=True):
            records = chunk["records"]
            fallback += chunk["fallback_dispatches"]
            require(chunk["fallback_dispatches"] == 0 and records.keys() == expected,
                    "incomplete or substituted KL head dispatch")
            native += len(records)
            for name, record in records.items():
                info = head[1]
                require_launch_geometry(name, info, record, m)
                operator = labels[rank][name]
                op = scope.operators[operator]
                require(op.rank == rank and tuple(op.modules) == (name,) and op.structure == "dense"
                        and (*op.role_rows, op.columns) == info["local_shape"]
                        and op.candidate(op.reference_rungs[0]) == info["format"]
                        and record.get("kind") == "dense"
                        and record["state"] == "served" and record["reason"] is None, "unexpected KL head launch")
                measured = [p for p, shape in scope.phases.items() if shape.batch_size == m]
                if measured:
                    require(all(workload_launch(op, checks[operator][p], p) == launch_identity(record)
                                for p in measured), "KL head launch differs from qualified phase")
                else:
                    require(image and image.endswith("@" + scope.runtime_image_digest)
                            and record["platform"] in {c["platform"] for c in checks[operator].values()},
                            "KL head runtime differs from Stage 2")
                    table = kl_runtime_eligibility(scope.tessera_commit, scope.contract_sha256, image,
                                                   scope.serving_source_sha256, contract_raw)
                    require(kl_head_cell_matches(table, op, record, m, image=image, execution_mode=scope.execution_mode,
                                                 serving_source_sha256=scope.serving_source_sha256),
                            "unqualified KL head launch")
    return native, fallback


def score_window(probe, tokens, destination, teacher):
    import numpy as np
    import torch
    from .kl_fisher import forward_kl_per_token

    hidden = probe.hidden
    require(hidden.ndim == 2 and len(hidden) == len(tokens) > 1, "invalid served hidden states")
    mapped, losses, divergence, dispatch = None, [], [], []
    if teacher and probe.rank == 0:
        with pinned_snapshot(teacher["path"], teacher["sha256"], "teacher window", Path(destination).parent) as path:
            mapped = np.load(path, mmap_mode="r", allow_pickle=False)
    with torch.inference_mode():
        first = 0
        for size in kl_chunk_rows(len(tokens)):
            start, first = first, first + size
            logits, record = probe.score_logits(hidden[start:first])
            dispatch.append(record)
            if first == len(tokens):
                break
            if probe.rank:
                continue
            logp = logits.double().log_softmax(-1)
            if mapped is None:
                mapped = np.lib.format.open_memmap(destination, mode="w+", dtype=np.float64,
                                                   shape=(len(tokens)-1, logits.shape[-1]))
            require(mapped.shape == (len(tokens)-1, logits.shape[-1]) and mapped.dtype == np.float64,
                    "teacher and served vocabulary differ")
            targets = torch.tensor(tokens[start+1:first+1],device=logp.device)[:,None]
            losses.extend((-logp.gather(-1,targets)).flatten().tolist())
            if teacher:
                ref = torch.from_numpy(mapped[start:first].copy()).to(logp.device)
                divergence.extend(forward_kl_per_token(logp,ref).tolist())
            else:
                mapped[start:first] = logp.cpu().numpy()
    probe.hidden = None
    evidence = dict(rank=probe.rank, dispatch=dispatch)
    if probe.rank:
        return evidence
    require(all(isfinite(x) for x in losses) and all(isfinite(x) and x >= -1e-12 for x in divergence), "invalid logits")
    head = logits[0].float().log_softmax(-1)
    return dict(**evidence, nll=mean(losses), kl=max(0.,mean(divergence)) if teacher else None,
                token=int(head.argmax()), logp=float(head.max()))


def audit_wires(checkpoint, modules):
    from safetensors import safe_open
    from tessera.fused_frame import parse_fused

    expected = defaultdict(list)
    for info in modules.values():
        for role in info["roles"]:
            key = role["wire"] if "source_layout" in info else info["source_module"] + ".wire_bytes"
            expected[key].append((role["role"],role["rows"],role["cached_blob_sha256"]))
    digests, size = {}, 0
    for shard in sorted(checkpoint.glob("*.safetensors")):
        with safe_open(shard, framework="pt",device="cpu") as f:
            for key in f.keys():
                if key not in expected:
                    require(not key.endswith((".wire",".wire_bytes")), f"undeclared exported wire {key}")
                    continue
                data = f.get_tensor(key).numpy().tobytes()
                require(key not in digests and [(v.name,v.rows,bytes_sha256hex(v.blob)) for v in parse_fused(data)] == expected[key],
                        f"invalid exported frame {key}")
                digests[key] = bytes_sha256hex(data)
                size += len(data)
    require(digests.keys() == expected.keys() and size == sum(v["container_bytes"] for v in modules.values()),
            "exported wire or container roster differs")
    return digests


def stage4_scope(spec, base):
    from .commingling_receipt import ComminglingScope

    scope = ComminglingScope.parse(read_pin(base, spec["scope"]))
    require(scope.profile_sha256 == spec["plan_inputs"]["sha256"], "Stage 4 plan differs from Stage 2 scope")
    stage2 = read_pin(base, spec["receipt"])
    require(ComminglingScope.parse(stage2["scope"]).digest() == scope.digest()
            and spec["gate_ids"]["sha256"] == stage2["evidence"]["gate_ids"]["sha256"],
            "gate windows or receipt differ from Stage 2")
    return scope


def workload_phases(frontier, scope):
    phases = frontier["phase_labels"]
    require(frontier["scope_digest"] == scope.digest() and phases and len(set(phases)) == len(phases)
            and [scope.phases[p].M for p in phases] == [m for m,n in frontier["workload"]["phases"] if n],
            "frontier workload phases differ from scope")
    return phases


def dispatch_labels(formats, degree):
    return [{name: (f"rank{r}/" if r else "") + f"{fmt}/{name}" for name, fmt in formats.items()}
            for r in range(degree)]


def launch_identity(record):
    return [record[k] for k in ("symbol", "decoder", "contract", "platform")]


def workload_launch(op, check, phase):
    require(check["agreement"]["agrees"] is True and not check["problems"], "unqualified workload launch")
    return [*op.launches[phase], op.activation_contract, check["platform"]]


def workload_evidence(phases, gate_coords, scope, labels, checks, *, head=None):
    require(len(labels) == scope.tensor_parallel and all(labels), "incomplete workload ranks")
    evidence = {}
    for phase in phases:
        shape = scope.phases[phase]
        coords = gate_coords[phase]
        windows, length = coords["windows"], coords["context_length"]
        require(len(windows) == shape.batch_size and length == shape.context_length
                and len(windows)*length == shape.M and windows and length > 0
                and len(set(windows)) == len(windows) and all(type(i) is int and i >= 0 for i in windows),
                f"held-out workload coordinates differ at {phase}")
        ranks = []
        for rank, owners in enumerate(labels):
            records = {}
            for name, operator in owners.items():
                op = scope.operators[operator]
                check = checks[operator][phase]
                require(op.rank == rank and tuple(op.modules) == (name,), f"unqualified workload operator {operator}/{phase}")
                records[operator] = (["dense"] if name == head else []) + workload_launch(op, check, phase)
            ranks.append(records)
        evidence[phase] = dict(coordinates=coords, ranks=ranks)
    return evidence


def run_workload(phases, gate_coords, ids, scope, labels, checks, forward, *, head=None):
    expected = workload_evidence(phases, gate_coords, scope, labels, checks, head=head)
    coverage, platforms = {}, set()
    for phase, proof in expected.items():
        coords = proof["coordinates"]
        windows, length = coords["windows"], coords["context_length"]
        require(all(i < len(ids) and length <= len(ids[i]) for i in windows), "workload exceeds gate windows")
        rows, _ = forward([ids[i][:length] for i in windows], mode="whole", routes={})
        ranks = []
        for rank, (row, owners) in enumerate(zip(rows, labels, strict=True)):
            require(row["rank"] == rank and row["records"].keys() == owners.keys(), "incomplete workload dispatch")
            records = {owners[n]: ([r.get("kind")] if n == head else []) + launch_identity(r)
                       for n, r in row["records"].items()}
            ranks.append(records)
            platforms.update(r[-1] for r in records.values())
        coverage[phase] = dict(coordinates=coords, ranks=ranks)
        require(coverage[phase] == proof, f"served workload launch differs at {phase}")
    return coverage, platforms


def campaign_export_metadata(scope, *, image, platform, modules, assignment, manifest):
    from .tessera_serving_scope import ServingTarget, scope_provenance

    target = ServingTarget(platform, image, scope.execution_mode, "resident")
    contexts = {unit: target.context("routed_moe" if "source_layout" in info else "dense")
                for info in modules.values() for unit in info["member_order"] if unit in assignment}
    return {"tessera_serving_scope": scope_provenance(target, contexts, tp_degree=scope.tensor_parallel),
            **({"tessera_hessian": manifest["tessera_hessian"]} if manifest.get("tessera_hessian") else {})}


def matches_serving_scope(runtime, scope):
    return (runtime["contract_sha256"] == scope.contract_sha256 and runtime["tp"] == scope.tensor_parallel
            and runtime["image_digest"] == scope.runtime_image_digest and runtime["tessera_commit"] == scope.tessera_commit
            and runtime.get("serving_source_sha256") == scope.serving_source_sha256
            and runtime["execution_mode"] == scope.execution_mode and runtime["decode_once"] == scope.tessera_e4m3_decode_once)


def served_arm(spec, base, output, plan, modules, assignment, runtime, call, forward, labels, manifest_ref, scope, scales,
               *, contract_raw=None):
    from .kl_measurement import summarize_per_sequence_kl
    from .layer_config import PACT_V2_SERVED_VALIDATION_SCHEMA
    from .pact_campaign_probe import read_tensors

    require(matches_serving_scope(runtime, scope) and runtime["flags"] == scope.runtime_flags, "different Stage 2 runtime")
    teacher = spec["kind"] == "teacher"
    ids = read_tensors(base, spec["gate_ids"])["input_ids"].tolist()
    gate = spec["gate_ids"]["sha256"]
    require(len(ids) >= 2 and all(len(row) > 1 for row in ids), "need at least two gate windows")
    receipt_pin = spec["receipt"]
    stage2 = read_pin(base, receipt_pin)
    if teacher:
        source = read_pin(base, spec["source_files"])
        require((next(iter(source.values())) if len(source) == 1 else codec.sha256(source)) == scope.checkpoint_sha256,
                "teacher differs from Stage 2 source")
    else:
        files = read_pin(base, spec["source_files"])
        require((next(iter(files.values())) if len(files)==1 else codec.sha256(files)) == scope.checkpoint_sha256,
                "served source differs from Stage 2")
        priced = read_pin(base,spec["prices"])
        require(priced["scope_digest"] == scope.digest(), "different price scope")
        gold = read_pin(base,spec["teacher_logits"])
        gold_dir = pin(base,spec["teacher_logits"]).path.parent
        require(gold["scope_digest"] == scope.digest() and gold["gate_ids_sha256"] == gate and gold["model_sha256"] == scope.checkpoint_sha256
                and len(gold["windows"]) == len(ids), "wrong held-out teacher")
    windows, losses, kl = [], [], []
    native = fallback = 0
    if not teacher:
        receipt_dir = pin(base, receipt_pin).path.parent
        protocol_ref = stage2["evidence"]["protocol"]
        require(protocol_ref["sha256"] == scope.protocol_sha256, "different Stage 2 protocol")
        protocol = read_pin(receipt_dir, protocol_ref)
        phases = tuple(scope.phases)
        if spec["kind"] == "pact":
            frontier = read_pin(base,spec["frontier"])
            phases = workload_phases(frontier, scope)
        head = kl_head_module(modules, plan)
        head_name = head[0] if head else None
        coverage, platforms = run_workload(phases, protocol["gate_phases"], ids, scope, labels,
                                            priced["cell_launch_agreement"], forward, head=head_name)
        native = sum(len(ops) for phase in coverage.values() for ops in phase["ranks"])
        head_dispatches = []
    for i,tokens in enumerate(ids):
        rows,generations = forward([tokens], mode="logits", routes={})
        if not teacher:
            matches = [p for p,c in scope.phases.items() if (c.batch_size,c.context_length) == (1,len(tokens))]
            require(matches, "no Stage 2 phase for KL window")
            for row, owners in zip(rows, labels, strict=True):
                require(row["records"].keys() == owners.keys(), "incomplete KL dispatch")
                for name, rec in row["records"].items():
                    key = owners[name]
                    require((name != head_name or rec.get("kind") == "dense")
                            and all(scope.operators[key].launches[p] == (rec["symbol"],rec["decoder"])
                                and priced["cell_launch_agreement"][key][p]["agreement"]["agrees"] is True
                                and priced["cell_launch_agreement"][key][p]["platform"] == rec["platform"] for p in matches),
                            "KL dispatch differs from qualified phase")
            native += sum(len(row["records"]) for row in rows)
        path = output / f"window-{i}.npy"
        ref = None if teacher else dict(gold["windows"][i],path=str(pin(gold_dir,gold["windows"][i]).path))
        scores = call("logits",tokens=tokens,destination=str(path),teacher=ref)
        if not teacher:
            ranks = [{k: v[k] for k in ("rank", "dispatch")} for v in scores]
            observed, substituted = kl_dispatch_counts(
                ranks, head, len(tokens), scope, priced["cell_launch_agreement"],
                image=priced["inputs"]["image"] if head else None, contract_raw=contract_raw)
            native += observed
            fallback += substituted
            if head:
                head_dispatches.append(ranks)
        value = scores[0]
        generated, = generations[0].outputs
        token, = generated.token_ids
        require(value["token"] == token and isclose(generated.logprobs[0][token].logprob,value["logp"],abs_tol=2e-4),
                "served sampler differs from full-vocabulary head")
        losses.append(value["nll"])
        if teacher:
            windows.append(dict(path=path.name,sha256=file_sha256hex(path)))
        else:
            kl.append(value["kl"])
    teacher_ref = (write(output,"teacher_logits.json",codec.encoded(dict(windows=windows,gate_ids_sha256=gate,scope_digest=scope.digest(),
                   model_sha256=scope.checkpoint_sha256))) if teacher else spec["teacher_logits"])
    metrics = dict(eval_window_count=len(ids), teacher_logits_sha256=teacher_ref["sha256"], gate_ids_sha256=gate,
                   ppl=exp(mean(losses)), nll_per_sample=losses)
    arm = dict(arm_name=campaign_label(spec["arm"]), kind=spec["kind"],stage2_scope_digest=scope.digest(),runtime=runtime,
        teacher_logits=teacher_ref, model_sha256=scope.checkpoint_sha256, metrics=metrics,verdict="pass")
    if teacher:
        write(output,"arm.json",codec.encoded(arm))
        return
    metrics.update(kl_per_sample=kl,kl_tail_domain="sequence",kl_mean=mean(kl),kl_stderr=stdev(kl)/sqrt(len(kl)),
                   **{k:v for k,v in summarize_per_sequence_kl(kl).items() if k in ("kl_p95","kl_p99","kl_max")})
    binaries = protocol["native_extensions"]
    require(codec.sha256(dict(packages=runtime["packages"], native_extensions=binaries)) == scope.kernel_build_sha256,
            "serving toolchain differs from Stage 2")
    for rank, loaded in enumerate(call("extensions")):
        require(loaded and loaded.items() <= binaries[str(rank)].items(), "served kernel differs from Stage 2")
    rows = call("inventory",labels=labels)
    resident = [row["resident_cuda_bytes"] for row in rows]
    containers = {n:v["container_bytes"] for n,v in modules.items()}
    checkpoint = Path(spec["checkpoint"])
    from .pact_campaign_prices import frame_identity
    for name, info in modules.items():
        frame = priced["frames"][f"{info['format']}/{name}"]
        require(all(frame[key] == v for key,v in frame_identity(info, scales.get(name)).items()),
                f"served roles or activation scales differ from priced wires at {name}")
    digests = audit_wires(checkpoint,modules)
    wire = sum(containers.values())
    from .pact_campaign_control import served_weight_digest
    artifact = dict(weight_content_sha256=served_weight_digest(checkpoint),quantizable_params=priced["quantizable_params"],wire_bytes=wire,container_bytes=containers,
        payload_bpp=8*(wire-sum(priced["fixed_frames"].values()))/priced["quantizable_params"],
        wire_digests=digests, exported_wire_sha256=codec.sha256(digests), assignment_sha256=codec.sha256(assignment),
        manifest=manifest_ref)
    dispatch = dict(gate_ids_sha256=gate, manifest_sha256=manifest_ref["sha256"], phases=coverage)
    if head_dispatches:
        dispatch["kl_head"] = head_dispatches
    artifact["workload_dispatch"] = dispatch
    if arm["kind"] == "pact":
        point, = [p for p in frontier["points"] if p["point_id"] == spec["point_id"]]
        require(frontier["schedule_sha256"] == priced["schedule"]["sha256"] and point["assignment"] == assignment
                and point["resident_by_rank"] == resident and point["wire_bytes"] == wire, "PACT point differs from live arm")
        receipt = dict(schema=PACT_V2_SERVED_VALIDATION_SCHEMA,frontier_sha256=spec["frontier"]["sha256"],
            point_id=point["point_id"],assignment_sha256=codec.sha256(assignment),scope_digest=scope.digest(),
            proposal_config_sha256=spec["proposal"]["sha256"],exported_wire_sha256=artifact["exported_wire_sha256"],
            runtime_contract_sha256=scope.contract_sha256,serve_mode="resident",tessera_e4m3_decode_once=runtime["decode_once"],
            teacher_logits_sha256=teacher_ref["sha256"],eval_window_count=len(ids),payload_bpp=artifact["payload_bpp"],
            quantizable_params=artifact["quantizable_params"],
            full_vocab_kl_mean=metrics["kl_mean"],full_vocab_kl_stderr=metrics["kl_stderr"],ppl=metrics["ppl"],
            kl_tail={k:metrics[k] for k in ("kl_p95","kl_p99","kl_max")},live_resident_bytes=resident,
            solver_resident_by_rank=point["resident_by_rank"],resident_cap_bytes=frontier["caps"]["resident"],
            workload_dispatch_sha256=codec.sha256(dispatch),native_dispatches=native,fallback_dispatches=fallback,verdict="pass")
        proposal = read_pin(base,spec["proposal"])
        require(proposal["__prismaquant__"]["prefill_frontier_replay"]["point_id"] == point["point_id"], "different replay")
        platform, = platforms
        export_metadata = campaign_export_metadata(scope, image=spec["image"], platform=platform,
            modules=modules, assignment=assignment, manifest=read_pin(output, manifest_ref))
        arm["tessera_serving_scope"] = export_metadata["tessera_serving_scope"]
        if hessian := export_metadata.get("tessera_hessian"):
            arm["hessian"] = hessian
        receipt["export_metadata_sha256"] = codec.sha256(export_metadata)
        arm.update(replay=dict(case=spec["case"],point_id=point["point_id"]),
                   promotion_receipt=write(output,"served_validation.json",codec.encoded(receipt)))
    else:
        arm["workload_dispatch_sha256"] = codec.sha256(dispatch)
        endpoint = priced["uniform_endpoints"][spec["uniform_endpoint"]]
        require(arm["kind"] == "uniform" and endpoint["resident_by_rank"] == resident and endpoint["wire_bytes"] == wire
                and all(modules[n]["format"] == f for n,f in endpoint["format_by_block"].items()), "uniform census differs")
    backings = [b for row in rows for b in row["backings"]]
    require(native > 0 and all(resident), "empty live measurement")
    arm.update(artifact=artifact,assignment=write(output,"assignment.json",codec.encoded(assignment)),native_dispatches=native,
        fallback_dispatches=fallback,unmatched_or_missing_native_dispatches=0,resident_bytes=sum(resident),resident_delta_bytes=0,
        resident=write(output,"resident.json",codec.encoded(dict(backings=backings,resident_bytes=sum(resident),resident_delta_bytes=0))))
    write(output,"arm.json",codec.encoded(arm))
