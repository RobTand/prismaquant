#!/usr/bin/env python3
"""Deterministic artifact preparation/consumption for one real native panel.

Submit it as a Flux job (see the flux skill). This uses the existing source/Hessian
capture and one ProductionWeightCache entry; Tessera's separate producer owns
native runtime preparation and measurement. No allocator prices are invented.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import re


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"input artifact SHA256 mismatch: {path}")
    return Path(path)


def dump(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def load_canonical_capture(plan):
    # The shared v2 contract is emitted only after actual checkpoint missing-state
    # initialization and binds the census/runtime. Old captures are quarantined.
    if plan.get("schema") != "prismaquant.native_dense_preparation.v2":
        raise ValueError("native preparation requires a new canonical capture plan v2")
    raw = json.loads(checked(plan["capture"], plan["capture_sha256"]).read_text())
    if raw.get("schema") != "prismaquant.tessera_calibration_cache.v2":
        raise ValueError("native preparation refuses historical unqualified calibration captures")
    from prismaquant.tessera_calibration_cache import require_capture_contract
    capture = require_capture_contract(plan["capture"], expected_sha256=plan["capture_sha256"])
    if capture["identity"]["attention_implementation"] != "eager":
        raise ValueError("native preparation requires the actual eager source capture")
    census = json.loads(checked(plan["census"], capture["identity"]["census_sha256"]).read_text())
    from prismaquant.calibration_data import load_calibration_input
    identity = capture["identity"]["calibration"]
    tokens, calibration = load_calibration_input(plan["calibration_input"],
        expected_sha256=plan["calibration_input_sha256"], n_samples=identity["nsamples"], seqlen=identity["seqlen"])
    for key in ("fit_ids_sha256", "text_sha256", "source", "seed", "nsamples", "seqlen"):
        if calibration["provenance"][key] != identity[key]:
            raise ValueError(f"canonical capture and exact token draw disagree: {key}")
    return capture, census, identity, tokens, calibration


def prepare(args):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from tessera import cached_unit
    from prismaquant.native_operator_panel import EXECUTION, prepare_native_inputs
    from prismaquant.production_weight_cache import ProductionWeightCache
    from prismaquant.tessera_calibration_cache import prefetch_capture
    from prismaquant.tessera_formats import parse_tessera_format_name, tessera_wire_recipe
    from prismaquant.tessera_hessian import activation_source, encoder_kwargs
    from prismaquant.tessera_render import encode_tessera_unit, rung_accepts_hessian

    plan = json.loads(checked(args.plan, args.plan_sha256).read_text())
    if re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", plan["runtime_image"]) is None:
        raise ValueError("native preparation needs a full immutable image RepoDigest reference")
    capture, census, identity, tokens, calibration = load_canonical_capture(plan)
    del tokens
    unit, fmt = plan["unit"], plan["format"]
    source = census["expert_projection"]["producer"]["source"]
    if plan["probe_request"]["source_model"] != census["model"] or plan["probe_request"]["source_shards"] != source["files"]:
        raise ValueError("native preparation source differs from its canonical census")
    tensor_name = unit + ".weight"
    shard = Path(census["model"]) / source["tensors"][tensor_name]
    checked(shard, source["files"][shard.name])
    with safe_open(str(shard), framework="pt", device="cpu") as stored:
        weight = stored.get_tensor(tensor_name).to("cuda")
    (acts, hessians, counts, maxima), _ = prefetch_capture(plan["capture"], expected_sha256=plan["capture_sha256"],
        expected_identity=capture["identity"], census=census, names=[unit], device="cuda")
    rows = acts[unit].to(torch.bfloat16)
    from prismaquant import format_registry as fr
    spec = fr.get_format(fmt)
    amax = float(maxima[unit]) if spec.static_activation_contract is not None else None
    cache = ProductionWeightCache(weights={}, levers={"tessera_hessian_identity": identity},
                                  activation_max_abs={unit: amax} if amax is not None else {})
    family, rung = parse_tessera_format_name(fmt)
    recipe = tessera_wire_recipe(family, rung)
    uses_hessian = rung_accepts_hessian(fmt, recipe)
    activation = activation_source(hessians, identity) if uses_hessian else None
    kwargs = (encoder_kwargs(activation, unit, weight.shape[1], weight.device, scale_plane=recipe.scale_plane)
              if activation is not None else None)
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out / "preparation-plan.json", plan)
    with torch.inference_mode():
        rendered, blob = encode_tessera_unit(weight, fmt, activation_kwargs=kwargs,
            hessian_required=uses_hessian, recipe=recipe, verify=True)
    cache.weights[unit, fmt] = rendered
    encoding = cached_unit.encoding_input_identity(weight, unit, family.payload_grid(), int(rung), activation=activation)
    record = cached_unit.make_unit_record(blob, encoding, filename="weight.tessera")
    inputs, tensors = prepare_native_inputs(cache, weight, rows, unit=unit, format_name=fmt,
        calibration_receipt=calibration, wire_blob=blob, wire_record=record, encoding_identity=encoding,
        prefill_rows=plan["prefill_rows"], decode_rows=plan["decode_rows"],
        max_resident_bytes=plan["max_resident_bytes"],
        runtime_image=plan["runtime_image"])
    (args.out / "weight.tessera").write_bytes(blob)
    dump(args.out / "wire-record.json", record)
    save_file({key: tensor.detach().cpu().contiguous().clone() for key, tensor in tensors.items()},
              str(args.out / "tensors.safetensors"))
    cache.weights[unit, fmt] = rendered.detach().cpu()
    with (args.out / "production.pkl").open("wb") as stream:
        pickle.dump(cache, stream)
    inputs["artifacts"] = {name: sha256(args.out / name) for name in
        ("weight.tessera", "wire-record.json", "tensors.safetensors", "production.pkl")}
    inputs["preparation_plan_sha256"] = args.plan_sha256
    inputs["preparation_plan_file"] = "preparation-plan.json"
    inputs["source_capture"] = {"manifest_sha256": plan["capture_sha256"], "identity": capture["identity"],
                                "member_entry": capture["entries"][unit], "member_count": counts[unit]}
    inputs["runtime_image"] = plan["runtime_image"]
    inputs["probe_request"] = plan["probe_request"]
    dump(args.out / "inputs.json", inputs)
    dump(args.out / "request.json", {"schema": "tessera.native_dense_request.v1", "unit": unit,
        "format": fmt, "wire_path": "weight.tessera", "wire_record_path": "wire-record.json",
        "tensors_path": "tensors.safetensors", "runtime_image": plan["runtime_image"],
        "input_global_scale": inputs["activation"]["input_global_scale"], "execution": dict(EXECUTION)})
    print(json.dumps({"status": "prepared", "unit": unit, "format": fmt, "shape": inputs["shape"],
        "inputs_sha256": sha256(args.out / "inputs.json"), "request_sha256": sha256(args.out / "request.json"),
        "prefetch": inputs["prefetch"], "hessian_applied": uses_hessian}, sort_keys=True))


def freeze(args):
    from prismaquant.native_operator_panel import freeze_native_panel
    inputs = json.loads(checked(args.inputs, args.inputs_sha256).read_text())
    preflight = json.loads(checked(args.preflight, args.preflight_sha256).read_text())
    with checked(args.cost, args.cost_sha256).open("rb") as stream:
        cost = pickle.load(stream)
    row = cost["costs"][inputs["unit"]][inputs["format"]]
    panel = freeze_native_panel(inputs, preflight, row, cost_sha256=args.cost_sha256)
    if args.out.exists():
        raise ValueError("refuse overwriting frozen native panel")
    dump(args.out, panel)
    print(json.dumps({"status": "frozen", "panel_sha256": sha256(args.out)}, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--plan", required=True, type=Path)
    prep.add_argument("--plan-sha256", required=True)
    prep.add_argument("--out", required=True, type=Path)
    frozen = sub.add_parser("freeze")
    for name in ("inputs", "preflight", "cost"):
        frozen.add_argument("--" + name, required=True, type=Path)
        frozen.add_argument("--" + name + "-sha256", required=True)
    frozen.add_argument("--out", required=True, type=Path)
    consumed = sub.add_parser("consume")
    for name in ("receipt", "panel"):
        consumed.add_argument("--" + name, required=True, type=Path)
        consumed.add_argument("--" + name + "-sha256", required=True)
    consumed.add_argument("--memory-trace", type=Path)
    consumed.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "freeze":
        freeze(args)
    else:
        from prismaquant.native_operator_panel import consume_native_receipt
        panel = json.loads(checked(args.panel, args.panel_sha256).read_text())
        result = consume_native_receipt(args.receipt, expected_sha256=args.receipt_sha256,
            expected_panel=panel, memory_trace_path=args.memory_trace)
        if args.out.exists():
            raise ValueError("refuse overwriting native observation")
        dump(args.out, result)
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
