"""Run an offline decoded G3 screen. This is not served KL."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from functools import cache
import io
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import torch

from .digests import DIRECT_ASCII_STRICT, bytes_sha256hex, file_sha256hex
from .g3_numerics import token_kl
from .quality_replay import (
    _g3_fidelity, _g3_json, _g3_positive, finite_number, g3_inputs, read_binding,
)
from .quality_stage import (
    SCHEMA, artifact, cli, g3_candidate_binding, join_shards, ordered_shards, replica, runtime_identity, shard_record, take_shard,
)


def _array(row, shape, *, verify):
    path = Path(row["path"])
    before = path.stat()
    if verify and file_sha256hex(path) != row["file_sha256"]:
        raise ValueError(f"array checksum differs: {path}")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.dtype != np.float32 or tuple(array.shape) != tuple(shape):
        raise ValueError(f"array geometry or dtype differs: {path}")
    if verify:
        if not np.isfinite(array).all():
            raise ValueError(f"array contains nonfinite logits: {path}")
        if row.get("array_sha256") and bytes_sha256hex(memoryview(array).cast("B")) != row["array_sha256"]:
            raise ValueError(f"array data checksum differs: {path}")
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise ValueError(f"array changed during read: {path}")
    return array


def prepare_g3(config, *, verify=False, check_device=True):
    """Read the declared population, actual prefix IDs and paired teacher."""
    protocol, teacher, inputs, names, retained = g3_inputs(config)
    length, vocab = protocol["context_length"], protocol["vocab_size"]
    for row in teacher["arrays"]:
        _array(row, (length-1, vocab), verify=verify)
    device = torch.device(config["device"])
    if device.type not in ("cpu", "cuda"):
        raise ValueError("G3 device must be CPU or CUDA")
    if check_device and device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("G3 requested CUDA without a visible device")
    candidate = config["candidate"]
    if retained is not None:
        for row in retained["arrays"]:
            _array(row, (length-1, vocab), verify=False)
    elif candidate["backend"] == "streamed":
        from .stage_inputs import source_prefetch
        source_prefetch(candidate)
        _g3_positive(candidate["max_resident_bytes"], "max_resident_bytes")
        if not isinstance(candidate["assignments"], list):
            raise ValueError("assignments must be an explicit array; empty denotes the source control")
        if len({row["qname"] for row in candidate["assignments"]}) != len(candidate["assignments"]):
            raise ValueError("duplicate G3 weight assignment")
    else:
        raise ValueError("unsupported G3 candidate backend")
    return protocol, teacher, inputs, names, device, retained


def preflight_g3(config):
    protocol, teacher, inputs, names, device, retained = prepare_g3(config, check_device=False)
    return {"identity": {"teacher": config["teacher"], "tokenizer": config["tokenizer"],
                         "candidate_inputs": g3_candidate_binding(config),
                         "source_model_identity": teacher.get("source_model_identity", teacher.get("source"))},
            "population": {"window_ids": names, "windows": len(inputs),
                "input_tokens": len(inputs[0][0]), "scored_positions_per_window": protocol["context_length"]-1,
                "prefix_ids": protocol["prefix_ids"], "vocab_size": protocol["vocab_size"],
                "device": "cpu", "requested_device": str(device), "backend": config["candidate"]["backend"]},
            "limitations": ["Preflight reads configuration and array shapes. It does not measure quality."]}


def decode_render(row, *, device, reader=None, shape=None):
    """Decode actual wire bytes through the accepted or public reader."""
    render = row["render"]
    raw = read_binding(render["wire"], "G3 rendered wire")
    if render["kind"] == "exl3":
        from .g3_exl3 import decode_wire
        decoded = decode_wire(raw, render["in_features"], render["out_features"], device=device)
    elif render["kind"] == "tessera":
        if reader is None:
            from tessera import unit_artifact as reader
        if shape is not None:
            artifact = reader if hasattr(reader, "parse_unit_metadata") else sys.modules[
                reader.identity["namespace"] + ".unit_artifact"]
            geometry = artifact.parse_unit_metadata(raw).manifest.geometry
            if (geometry.rows, geometry.columns) != tuple(shape):
                raise ValueError("G3 Tessera wire geometry differs")
        decoded = reader.read_unit_artifact(raw, device=device)
    else:
        raise ValueError("unsupported G3 rendered wire kind")
    return decoded.to(torch.bfloat16)


def _activation_plan(candidate, runner, projected):
    from .g3_activation import StaticScale, UnitSpec

    @cache
    def scale_table():
        from safetensors.torch import load
        receipt = _g3_json(candidate["static_scales"], "G3 selected scale receipt")
        if receipt.get("schema") != "prismaquant.selected_priced_scales.v1":
            raise ValueError("G3 static scales need the selected calibration receipt")
        groups = (receipt.get("activation_scale_grouping_declaration") or {}).get("groups", {})
        return load(read_binding(receipt["input_scales"], "G3 actual calibration scale tensors")), groups

    @cache
    def scalar(name):
        tensor = scale_table()[0].get(name + ".input_global_scale")
        if tensor is None or tensor.numel() != 1 or not 0 < float(tensor) < float("inf"):
            raise ValueError(f"{name}: invalid G3 input global scale")
        return tensor.float().reshape(())

    @cache
    def reduction(group):
        members = scale_table()[1].get(group, {}).get("members", [])
        if not members or len(set(members)) != len(members):
            raise ValueError("G3 routed scale group missing or duplicate")
        values = torch.stack([scalar(name) for name in members])
        return frozenset(members), float(values.reciprocal().max().reciprocal())

    plan = {}
    for item in candidate.get("activation_specs", []):
        item = dict(item)
        name = item["qname"]
        layer = runner.layer_index_for_qname(name)
        declared = item.pop("layer", layer)
        if type(declared) is not int or declared != layer:
            raise ValueError(f"{name}: G3 activation layer differs")
        if item["kind"] == "routed":
            member = projected.get(name)
            if member is None or (member.expert_id, member.projection_name) != (item["expert"], item["role"]):
                raise ValueError(f"{name}: G3 routed projection differs")
        if (scale := item.get("scale")) is not None:
            source, group = scale["source"], scale["group"]
            if source != name + ".input_global_scale":
                raise ValueError(f"{name}: G3 scale source differs")
            members = tuple(scale.get("members", []))
            raw = effective = float(scalar(name))
            if item["kind"] == "routed":
                cohort, effective = reduction(group)
                if name not in cohort or len(members) != len(cohort) or set(members) != cohort:
                    raise ValueError(f"{name}: G3 routed scale group differs")
            item["scale"] = StaticScale(raw, effective, source, group, members)
        plan.setdefault(layer, []).append(UnitSpec(**item))
    return plan


def _production_cache(candidate):
    from .production_weight_cache import ProductionWeightCache

    cache = (pickle.loads(read_binding(candidate["production_cache"], "G3 production cache"))
             if candidate.get("production_cache") else ProductionWeightCache(weights={}, levers={}))
    if not isinstance(cache, ProductionWeightCache):
        raise ValueError("G3 requires the public ProductionWeightCache")
    if candidate.get("cache_dir"):
        cache.relocate(candidate["cache_dir"])
    return cache


def _install_weights(candidate, cache, rows, views):
    from .production_weight_cache import _cb_cache_tensor_identity
    from .tessera_reader import load_declared_reader

    budget = candidate["max_resident_bytes"]
    cached, wires = {}, []
    baseline = sum(cache._window_resident_storages().values())
    for row in rows:
        name = row["qname"]
        view = views[name]
        if view.is_meta or _cb_cache_tensor_identity(view)["content_sha256"] != row["source_sha256"]:
            raise ValueError(f"{name}: installed source bytes differ")
        if row["format"] == "SOURCE":
            continue
        key = cache.resolve_key(name, row["format"])
        if (render := row.get("render")) is None:
            if key is None or key in cached:
                raise ValueError(f"{name}: missing or aliased G3 cache key")
            cached[key] = row
            continue
        if key is not None:
            raise ValueError("G3 assignment names both cache and wire render")
        if render["kind"] == "exl3" and (render["out_features"], render["in_features"]) != tuple(view.shape):
            raise ValueError(f"{name}: G3 EXL3 wire geometry differs")
        # One wire at a time. Reserve eight 64-bit planes for unpacking,
        # shifts, intermediate codes and reconstruction, plus the BF16 result.
        if baseline + view.numel() * (8 * 8 + 2) > budget:
            raise ValueError(f"{name}: G3 decode exceeds its resident budget")
        wires.append(row)

    def install(row, rendered):
        view = views[row["qname"]]
        rendered = rendered.to(torch.bfloat16)
        if rendered.shape != view.shape or not torch.isfinite(rendered).all():
            raise ValueError(f"{row['qname']}: rendered geometry or values differ")
        if _cb_cache_tensor_identity(rendered)["content_sha256"] != row["rendered_sha256"]:
            raise ValueError(f"{row['qname']}: decoded rendered bytes differ")
        view.copy_(rendered)

    limits = dict(max_resident_bytes=budget, max_workers=1)
    windows = cache.plan_resident_windows(list(cached), **limits)
    for window in windows:
        with cache.resident_window(window, **limits):
            for key in window:
                install(cached[key], cache.get_resident(*key))
    reader = (load_declared_reader(candidate.get("reader"))
              if any(row["render"]["kind"] == "tessera" for row in wires) else None)
    for row in wires:
        view = views[row["qname"]]
        install(row, decode_render(row, device=view.device, reader=reader, shape=view.shape))


def _stream(config, protocol, inputs, consume):
    from .cost_streaming import build_streamed_causal_lm
    from .model_profiles import detect_profile
    from .routed_experts import profile_declared_packed_expert_projections, refresh_packed_expert_projections
    from .stage_inputs import source_prefetch
    from .g3_activation import inject_layer
    from .dev_mode import seal_check
    from .joint_aura import source_execution_identity

    candidate = config["candidate"]
    profile = detect_profile(candidate["model"])
    policy = _g3_json(candidate["source_derivative"], "G3 source derivative") if candidate.get("source_derivative") else None
    runner = build_streamed_causal_lm(candidate["model"], device=torch.device(config["device"]),
        dtype=torch.bfloat16, offload_folder=candidate["offload_folder"], profile=profile,
        attn_implementation="eager", source_derivative=policy, **source_prefetch(candidate))
    try:
        runner.model.eval()
        modules = dict(runner.model.named_modules())
        projected = {member.qname: member for member in profile_declared_packed_expert_projections(runner.model, profile)}
        rows_by_layer = {}
        for row in candidate["assignments"]:
            rows_by_layer.setdefault(runner.layer_index_for_qname(row["qname"]), []).append(row)
        cache = _production_cache(candidate)
        specs_by_layer = _activation_plan(candidate, runner, projected)
        installed = set()
        execution = source_execution_identity(runner.model)
        if config.get("recorded_source_execution") is not None:
            seal_check("G3 source execution", config["recorded_source_execution"], execution,
                       where="G3", refusal=lambda: ValueError("recorded source execution differs"))
        visited = []
        def visitor(layer, forward_batch):
            rows = rows_by_layer.get(layer, [])
            live = {member.qname: member.weight for member in refresh_packed_expert_projections(
                [projected[row["qname"]] for row in rows if row["qname"] in projected], profile)}
            views = {row["qname"]: live[row["qname"]] if row["qname"] in live else modules[row["qname"]].weight.data
                     for row in rows}
            _install_weights(candidate, cache, rows, views)
            specs = specs_by_layer.get(layer, [])
            packed = {projected[s.qname].module for s in specs if s.kind == "routed"}
            if len(packed) > 1:
                raise ValueError("G3 activation plan has more than one packed module in a layer")
            hooks = inject_layer(runner.layers[layer], specs, tp=protocol["tensor_parallel_size"],
                unit_views=views, unit_modules=modules, packed_module=next(iter(packed), None),
                allow_empty=True) if specs else nullcontext()
            with hooks as telemetry:
                if telemetry is not None:
                    installed.update(telemetry["activation_names"])
                for tokens in inputs:
                    forward_batch(tokens)
            visited.append(layer)
        with torch.inference_mode():
            runner.visit_layer_batches(inputs, visitor, output_consumer=consume)
        expected = {s.qname for specs in specs_by_layer.values() for s in specs if s.family != "BF16"}
        if installed != expected:
            raise ValueError("G3 traversal omitted declared activations")
        if visited != list(range(runner.num_layers)):
            raise ValueError("G3 traversal omitted or reordered layers")
        return {"backend": "streamed", "profile": type(profile).__name__, "source_execution": execution, "layers": visited,
                "source_prefetch": runner.context.prefetch_summary()}
    finally:
        runner.shutdown()


def measure_g3(config, output, *, shard=None):
    """Measure all windows, or return the shard record of part ``shard = (index, count)``."""
    protocol, teacher, inputs, names, device, retained = prepare_g3(config)
    chosen = take_shard(range(len(inputs)), shard)
    rows, agreements, details = [], [], []
    next_window = 0
    def consume(index, logits):
        nonlocal next_window
        if index != next_window:
            raise ValueError("candidate output order changed")
        next_window, index = next_window + 1, chosen[index]
        if retained is None:
            shape = (1, protocol["context_length"]+len(protocol["prefix_ids"]), protocol["vocab_size"])
            if tuple(logits.shape) != shape:
                raise ValueError("candidate logit geometry differs")
            raw = logits[0, len(protocol["prefix_ids"]):-1].float()
        else:
            raw = logits.float()
        trow = teacher["arrays"][index]
        array = _array(trow, (protocol["context_length"]-1, protocol["vocab_size"]), verify=True)
        target = torch.from_numpy(np.array(array, copy=True)).to(device)
        vector = token_kl(target, raw, tile_rows=protocol["tile_rows"], require_cuda=device.type == "cuda")
        rows.append(vector)
        agreements.append(target.argmax(-1) == raw.argmax(-1))
        details.append({"window_id": names[index],
            "input_tokens_sha256": bytes_sha256hex(memoryview(inputs[index][0].detach().cpu().numpy()).cast("B")),
            "teacher_file_sha256": trow["file_sha256"],
            "teacher_array_sha256": bytes_sha256hex(memoryview(array).cast("B")),
            "candidate_array_sha256": bytes_sha256hex(memoryview(raw.cpu().numpy()).cast("B"))})
    with torch.inference_mode():
        if retained is not None:
            for index, window in enumerate(chosen):
                array = _array(retained["arrays"][window], (protocol["context_length"]-1, protocol["vocab_size"]), verify=True)
                consume(index, torch.from_numpy(np.array(array, copy=True)).to(device))
            execution = {"backend": "retained_logits", "candidate_receipt": config["candidate"]["receipt"]}
        else:
            execution = _stream(config, protocol, [inputs[i] for i in chosen], consume)
    if next_window != len(chosen):
        raise ValueError("candidate omitted paired windows")
    if shard is not None:
        owner = replica(source_prefetch=execution.pop("source_prefetch", None))
        return shard_record(_shard_binding(config, execution), owner, (
            (names[i], {"kl": kl.tolist(), "agreement": agree.tolist(), "detail": detail})
            for i, kl, agree, detail in zip(chosen, rows, agreements, details, strict=True)))
    return _g3_facts(config, output, protocol, teacher, names, device, execution, rows, agreements, details)


def _shard_binding(config, execution):
    return {"config": config, "execution": execution, "runtime": runtime_identity(config["device"])}


def join_g3(config, output, shards):
    """Compute the result from the shards of all windows, on the device of the configuration.

    The reductions run on that device because the replay of the result repeats them there. For the same reason this
    process must have the code, the libraries and the device type of the shards. The join authenticates
    the current teacher arrays and candidate files. With retained logits it also repeats the comparison, so the
    rows of a shard cannot differ from these arrays. A streamed forward is not repeated: pin its shard files.
    """
    protocol, teacher, _, names, device, _ = prepare_g3(config, verify=True)
    candidate = config["candidate"]
    execution = shards[0]["binding"]["execution"] if shards else {}
    if execution.get("backend") != candidate["backend"]:
        raise ValueError("G3 shards name no execution of the configured candidate backend")
    rows = join_shards(names, _shard_binding(config, execution), shards)
    positions = protocol["context_length"] - 1
    for row in rows:
        if (row.keys() != {"kl", "agreement", "detail"} or [type(v) for v in row["kl"]] != [float] * positions
                or [type(v) for v in row["agreement"]] != [bool] * positions):
            raise ValueError("a G3 shard has an incomplete window")
    if candidate["backend"] == "streamed":
        for row in candidate["assignments"]:
            if row.get("render"):
                read_binding(row["render"]["wire"], "G3 rendered wire")
        for name in ("production_cache", "source_derivative", "static_scales"):
            if candidate.get(name):
                read_binding(candidate[name], f"G3 {name}")
        execution = execution | {"source_prefetch": [
            shard["replica"]["source_prefetch"] for shard in ordered_shards(names, shards)]}
    elif DIRECT_ASCII_STRICT.encoded(rows) != DIRECT_ASCII_STRICT.encoded(
            [row for _, row in measure_g3(config, output, shard=(0, 1))["units"]]):
        raise ValueError("G3 shard rows differ from the comparison of the current arrays")
    return _g3_facts(config, output, protocol, teacher, names, device, execution,
                     [torch.tensor(row["kl"], dtype=torch.float64, device=device) for row in rows],
                     [torch.tensor(row["agreement"], dtype=torch.bool, device=device) for row in rows],
                     [dict(row["detail"]) for row in rows])


def _g3_facts(config, output, protocol, teacher, names, device, execution, rows, agreements, details):
    from .g3_numerics import g3_summary
    metrics, values, agreement_values, means, top1_means = g3_summary(rows, agreements)
    for row, mean, top1 in zip(details, means, top1_means, strict=True):
        row.update(mean_kl=mean, top1_agreement=top1)
    array_path = Path(output).with_suffix(".per_position_kl.npy")
    from .cost_stage_checkpoint import publish_new_bytes
    payload = io.BytesIO()
    np.save(payload, values, allow_pickle=False)
    if not publish_new_bytes(array_path, payload.getvalue()):
        raise ValueError("G3 per-position output already exists")
    agreement_path = Path(output).with_suffix(".per_position_top1_agreement.npy")
    payload = io.BytesIO()
    np.save(payload, agreement_values, allow_pickle=False)
    if not publish_new_bytes(agreement_path, payload.getvalue()):
        raise ValueError("G3 per-position agreement output already exists")
    return {"metrics": metrics,
        "identity": {"teacher": config["teacher"], "tokenizer": config["tokenizer"], "protocol": config["protocol"],
                     "panel": config["panel"],
                     "candidate_inputs": g3_candidate_binding(config),
                     "source_model_identity": teacher.get("source_model_identity", teacher.get("source")), "execution": execution,
                     "torch": torch.__version__},
        "population": {"device": str(device), "cuda_available": torch.cuda.is_available(), "skips": [],
            "window_ids": names, "windows": len(rows), "positions": int(values.size), "per_window": details,
            "measurement_fidelity": _g3_fidelity(protocol)}, "artifacts": [artifact(array_path), artifact(agreement_path)],
        "limitations": ["Offline decoded KL is not served KL.", "CPU execution does not qualify GLM or native kernels."]}


def _compare_g3(paths):
    results = [json.loads(path.read_bytes()) for path in paths]
    for result in results:
        if (result["schema"], result["stage"], result["measurement"]["status"]) != (SCHEMA, "g3_v2", "succeeded"):
            raise ValueError("Each input must contain a successful G3 measurement.")
    pick_teacher, baseline_teacher = (result["identity"]["teacher"] for result in results)
    if pick_teacher["sha256"] != baseline_teacher["sha256"]:
        raise ValueError("The teacher digests do not match.")
    names = _g3_json(pick_teacher, "G3 pick teacher")["windows"]
    read_binding(baseline_teacher, "G3 baseline teacher")
    if not isinstance(names, list) or len(names) != 25 or len(set(names)) != 25:
        raise ValueError("The teacher must contain 25 distinct window IDs.")
    means = []
    for result in results:
        identity = result["identity"]
        candidate = identity["candidate_inputs"]
        if candidate["backend"] == "retained_logits":
            g3_inputs(dict(identity, candidate=candidate))
        population = result["population"]
        count, rows = population["windows"], population["per_window"]
        if (type(count) is not int or count != len(names) or population["window_ids"] != names
                or [row["window_id"] for row in rows] != names):
            raise ValueError("The result windows do not match the teacher windows in order.")
        means.append([finite_number(row["mean_kl"], "mean_kl") for row in rows])
    deltas = [pick - baseline for pick, baseline in zip(*means, strict=True)]
    return {"pick_teacher": pick_teacher, "baseline_teacher": baseline_teacher,
            "per_window": [{"window_id": name, "delta_kl": delta} for name, delta in zip(names, deltas, strict=True)],
            "mean_delta_kl": sum(deltas) / len(deltas)}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "compare":
        parser = argparse.ArgumentParser(prog="python -m prismaquant.g3_v2 compare")
        parser.add_argument("pick", metavar="PICK_RESULT", type=Path)
        parser.add_argument("baseline", metavar="BASELINE_RESULT", type=Path)
        args = parser.parse_args(argv[1:])
        try:
            report = json.dumps(_compare_g3((args.pick, args.baseline)), allow_nan=False)
        except (KeyError, OSError, OverflowError, TypeError, ValueError) as error:
            parser.error(str(error))
        print(report)
        return 0
    return cli("g3_v2", measure_g3, preflight_g3, argv, join=join_g3)


if __name__ == "__main__":
    raise SystemExit(main())
