"""Measure full-vocabulary teacher KL and admit only reconciled vLLM rank censuses."""
from collections import defaultdict
from math import exp, isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex
from .pact_campaign_io import campaign_label, pin, read_pin, require, write


def score_window(probe, tokens, destination, teacher):
    import numpy as np
    import torch
    from .kl_fisher import forward_kl_per_token

    hidden = probe.hidden
    require(hidden.ndim == 2 and len(hidden) == len(tokens) > 1, "invalid served hidden states")
    mapped, losses, divergence = None, [], []
    if teacher and probe.rank == 0:
        path = Path(teacher["path"])
        require(file_sha256hex(path) == teacher["sha256"], "teacher window digest differs")
        mapped = np.load(path, mmap_mode="r", allow_pickle=False)
    with torch.inference_mode():
        for first in range(0, len(tokens)-1, 16):
            end = min(len(tokens)-1, first+16)
            logits = probe.model.compute_logits(hidden[first:end])
            if probe.rank:
                continue
            logp = logits.double().log_softmax(-1)
            if mapped is None:
                mapped = np.lib.format.open_memmap(destination, mode="w+", dtype=np.float64,
                                                   shape=(len(tokens)-1, logits.shape[-1]))
            require(mapped.shape == (len(tokens)-1, logits.shape[-1]) and mapped.dtype == np.float64,
                    "teacher and served vocabulary differ")
            targets = torch.tensor(tokens[first+1:end+1],device=logp.device)[:,None]
            losses.extend((-logp.gather(-1,targets)).flatten().tolist())
            if teacher:
                ref = torch.from_numpy(mapped[first:end].copy()).to(logp.device)
                divergence.extend(forward_kl_per_token(logp,ref).tolist())
            else:
                mapped[first:end] = logp.cpu().numpy()
        last = probe.model.compute_logits(hidden[-1:])
    probe.hidden = None
    if probe.rank:
        return None
    require(all(isfinite(x) for x in losses) and all(isfinite(x) and x >= -1e-12 for x in divergence), "invalid logits")
    head = last[0].float().log_softmax(-1)
    return dict(nll=mean(losses), kl=max(0.,mean(divergence)) if teacher else None,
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


def served_arm(spec, base, output, plan, modules, assignment, runtime, call, forward, labels, manifest_ref):
    from .commingling_receipt import ComminglingScope
    from .kl_measurement import summarize_per_sequence_kl
    from .layer_config import PACT_V2_SERVED_VALIDATION_SCHEMA
    from .pact_campaign_probe import read_tensors

    scope = ComminglingScope.parse(read_pin(base, spec["scope"]))
    require(runtime["contract_sha256"] == scope.contract_sha256 and runtime["tp"] == scope.tensor_parallel
            and runtime["image_digest"] == scope.runtime_image_digest and runtime["tessera_commit"] == scope.tessera_commit
            and runtime["flags"] == scope.runtime_flags and runtime["execution_mode"] == scope.execution_mode
            and runtime["decode_once"] == scope.tessera_e4m3_decode_once, "different Stage 2 runtime")
    teacher = spec["kind"] == "teacher"
    ids = read_tensors(base, spec["gate_ids"])["input_ids"].tolist()
    gate = spec["gate_ids"]["sha256"]
    require(len(ids) >= 2 and all(len(row) > 1 for row in ids), "need at least two gate windows")
    receipt_pin = spec["receipt"]
    stage2 = read_pin(base, receipt_pin)
    require(ComminglingScope.parse(stage2["scope"]).digest() == scope.digest()
            and gate == stage2["evidence"]["gate_ids"]["sha256"], "gate windows differ from Stage 2 evidence")
    if teacher:
        from tessera.serving_parts import source_identity
        from .pact_campaign_offload import bind_teacher_view
        checkpoint = Path(spec["checkpoint"])
        source = source_identity(Path(plan["model"]) if plan["shared_files"] else checkpoint)["files"]
        if plan["shared_files"]:
            bind_teacher_view(plan, checkpoint, source)
        require((next(iter(source.values())) if len(source) == 1 else codec.sha256(source)) == scope.checkpoint_sha256,
                "teacher differs from Stage 2 source")
    else:
        priced = read_pin(base,spec["prices"])
        require(priced["scope_digest"] == scope.digest(), "different price scope")
        gold = read_pin(base,spec["teacher_logits"])
        gold_dir = pin(base,spec["teacher_logits"]).path.parent
        require(gold["gate_ids_sha256"] == gate and gold["model_sha256"] == scope.checkpoint_sha256
                and len(gold["windows"]) == len(ids), "wrong held-out teacher")
    windows, losses, kl = [], [], []
    native = 0
    platforms = set()
    for i,tokens in enumerate(ids):
        rows,generations = forward([tokens], mode="logits", routes={})
        for r,row in enumerate(rows):
            for name,record in row["records"].items():
                op = scope.operators[labels[r][name]]
                phases = [p for p,coords in scope.phases.items() if coords.M == len(tokens)]
                require(phases and all(op.launches[p] == (record["symbol"],record["decoder"]) for p in phases),
                        "served launch differs from Stage 2")
                for phase in phases:
                    check = priced["cell_launch_agreement"][labels[r][name]][phase]
                    require(check["agreement"]["agrees"] is True and not check["problems"]
                            and record["platform"] == check["platform"] and record["contract"] == op.activation_contract,
                            f"unqualified Stage 4 launch at {name}/{phase}")
                    platforms.add(record["platform"])
            native += len(row["records"])
        path = output / f"window-{i}.npy"
        ref = None if teacher else dict(gold["windows"][i],path=str(pin(gold_dir,gold["windows"][i]).path))
        value = call("logits",tokens=tokens,destination=str(path),teacher=ref)[0]
        generated, = generations[0].outputs
        token, = generated.token_ids
        require(value["token"] == token and isclose(generated.logprobs[0][token].logprob,value["logp"],abs_tol=2e-4),
                "served sampler differs from full-vocabulary head")
        losses.append(value["nll"])
        if teacher:
            windows.append(dict(path=path.name,sha256=file_sha256hex(path)))
        else:
            kl.append(value["kl"])
    teacher_ref = (write(output,"teacher_logits.json",codec.encoded(dict(windows=windows,gate_ids_sha256=gate,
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
    receipt_dir = pin(base, receipt_pin).path.parent
    protocol = read_pin(receipt_dir, stage2["evidence"]["protocol"])
    binaries = protocol["native_extensions"]
    require(codec.sha256(dict(packages=runtime["packages"], native_extensions=binaries)) == scope.kernel_build_sha256,
            "serving toolchain differs from Stage 2")
    for rank, loaded in enumerate(call("extensions")):
        require(loaded and loaded.items() <= binaries[str(rank)].items(), "served kernel differs from Stage 2")
    rows = call("inventory",labels=labels)
    resident = [row["resident_cuda_bytes"] for row in rows]
    containers = {n:v["container_bytes"] for n,v in modules.items()}
    checkpoint = Path(spec["checkpoint"])
    for name, info in modules.items():
        frame = priced["frames"][f"{info['format']}/{name}"]
        require(codec.sha256(info["roles"]) == frame["roles_sha256"], f"served roles differ from priced wires at {name}")
    digests = audit_wires(checkpoint,modules)
    wire = sum(containers.values())
    artifact = dict(quantizable_params=priced["quantizable_params"],wire_bytes=wire,container_bytes=containers,
        payload_bpp=8*(wire-sum(priced["fixed_frames"].values()))/priced["quantizable_params"],
        wire_digests=digests, exported_wire_sha256=codec.sha256(digests), assignment_sha256=codec.sha256(assignment),
        manifest=dict(manifest_ref,path=str(checkpoint/manifest_ref["path"])))
    if arm["kind"] == "pact":
        frontier = read_pin(base,spec["frontier"])
        point, = [p for p in frontier["points"] if p["point_id"] == spec["point_id"]]
        require(frontier["schedule_sha256"] == priced["schedule"]["sha256"] and point["assignment"] == assignment
                and point["resident_by_rank"] == resident and point["wire_bytes"] == wire, "PACT point differs from live arm")
        receipt = dict(schema=PACT_V2_SERVED_VALIDATION_SCHEMA,frontier_sha256=spec["frontier"]["sha256"],
            point_id=point["point_id"],assignment_sha256=codec.sha256(assignment),scope_digest=scope.digest(),
            proposal_config_sha256=spec["proposal"]["sha256"],exported_wire_sha256=artifact["exported_wire_sha256"],
            runtime_contract_sha256=scope.contract_sha256,serve_mode="resident",tessera_e4m3_decode_once=runtime["decode_once"],
            teacher_logits_sha256=teacher_ref["sha256"],eval_window_count=len(ids),payload_bpp=artifact["payload_bpp"],
            full_vocab_kl_mean=metrics["kl_mean"],full_vocab_kl_stderr=metrics["kl_stderr"],ppl=metrics["ppl"],
            kl_tail={k:metrics[k] for k in ("kl_p95","kl_p99","kl_max")},live_resident_bytes=resident,
            solver_resident_by_rank=point["resident_by_rank"],resident_cap_bytes=frontier["caps"]["resident"],
            native_dispatches=native,fallback_dispatches=0,verdict="pass")
        proposal = read_pin(base,spec["proposal"])
        require(proposal["__prismaquant__"]["prefill_frontier_replay"]["point_id"] == point["point_id"], "different replay")
        from .tessera_serving_scope import ServingTarget, scope_provenance
        platform, = platforms
        target = ServingTarget(platform, spec["image"], runtime["execution_mode"], "resident")
        contexts = {unit: target.context("routed_moe" if "source_layout" in info else "dense")
                    for info in modules.values() for unit in info["member_order"] if unit in assignment}
        arm["tessera_serving_scope"] = scope_provenance(target, contexts)
        export_metadata = dict(tessera_serving_scope=arm["tessera_serving_scope"])
        if hessian := read_pin(checkpoint,manifest_ref).get("tessera_hessian"):
            arm["hessian"] = hessian
            export_metadata["tessera_hessian"] = hessian
        receipt["export_metadata_sha256"] = codec.sha256(export_metadata)
        arm.update(replay=dict(case=spec["case"],point_id=point["point_id"]),
                   promotion_receipt=write(output,"served_validation.json",codec.encoded(receipt)))
    else:
        endpoint = priced["uniform_endpoints"][spec["uniform_endpoint"]]
        require(arm["kind"] == "uniform" and endpoint["resident_by_rank"] == resident and endpoint["wire_bytes"] == wire
                and all(modules[n]["format"] == f for n,f in endpoint["format_by_block"].items()), "uniform census differs")
    backings = [b for row in rows for b in row["backings"]]
    require(native > 0 and all(resident), "empty live measurement")
    arm.update(artifact=artifact,assignment=write(output,"assignment.json",codec.encoded(assignment)),native_dispatches=native,
        fallback_dispatches=0,unmatched_or_missing_native_dispatches=0,resident_bytes=sum(resident),resident_delta_bytes=0,
        resident=write(output,"resident.json",codec.encoded(dict(backings=backings,resident_bytes=sum(resident),resident_delta_bytes=0))))
    write(output,"arm.json",codec.encoded(arm))
