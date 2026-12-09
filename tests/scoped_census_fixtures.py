"""Synthetic scoped Tessera checkpoints and their ship evidence."""
from copy import deepcopy
import hashlib
import json

from prismaquant import lane_eligibility as lane, shipcard, tessera_shipcard
from prismaquant import tessera_route_receipt as receipt
from prismaquant.digests import canonical_json_sha256
from prismaquant.shipcard_slots import make_record
from tessera import image_metadata


IMAGE = "example/runtime@sha256:" + "a" * 64
FORMAT = "TESSERA_E4M3_K1_R1024"
FAMILY = "TESSERA_E4M3_K1"
OWNER = "model.layers.0.feed_forward.experts"


def _text(value):
    return json.dumps(value, indent=2) + "\n"


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _scope_fields(scope):
    return {"tessera_serving_scope_sha256": canonical_json_sha256(scope, where="fixture scope"),
            "tessera_serving_target": deepcopy(scope["target"])}


def _launch(image):
    """The launcher record Tessera's resolver emits for ``image`` pinned and
    present, typed here; test_the_typed_launch_record_is_the_producers checks it."""
    return {"schema": "tessera.runtime_image/1", "requested": image,
            "requested_tag": None, "pinned": image, "required": image,
            "gated": True, "present": True, "repo_digests": [image],
            "resolved_digest": image.rsplit("@", 1)[1], "resolved_reference": image,
            "local_id": "fixture", "refused": False, "reason": "pinned", "fix": None}


def fixture(tmp_path, monkeypatch, *, structure="routed_moe", image=IMAGE, owner=None, operator=None):
    owner = owner or (OWNER if structure == "routed_moe" else "model.layers.0.self_attn.o_proj")
    target = {"platform": "sm_121", "runtime_image": image,
              "execution_mode": "eager", "residency": "resident"}
    context = {**target, "structure": structure}
    roles = []
    groups = {"w13": {"rows": 128, "columns": 128, "q256": 1024,
                      "roles": [["gate_proj", 64], ["up_proj", 64]], "wire_stride": 4096},
              "w2": {"rows": 128, "columns": 64, "q256": 1024,
                     "roles": [["down_proj", 128]], "wire_stride": 4096}}
    if structure == "routed_moe":
        for expert in range(2):
            for group, row in groups.items():
                for name, rows in row["roles"]:
                    source = f"{owner}.{expert}.{name}.weight"
                    roles.append({"tensor": source, "source_tensor": source,
                                  "source_layout": "unpacked_per_expert",
                                  "source_slice": {"expert": expert, "selector": "whole", "transpose": False},
                                  "expert": expert, "group": group, "role": name,
                                  "rows": rows, "cols": row["columns"], "q256": 1024,
                                  "wire_bytes": 20608 if row["columns"] == 128 else 20736,
                                  "grid": "E4M3", "family": "TESSERA_FP8"})
        scheme = {"family": "TESSERA_FP8", "structure": structure, "grid": "E4M3",
                  "body": "WINDOW", "plane": "CHANNEL", "experts": 2, "groups": groups}
        symbol, decoder, kind = "vllm.fused_moe.modular_kernel:TRITON", "torch_materialize_stock", "moe"
    else:
        roles = [{"tensor": owner + ".weight", "role": "o_proj", "rows": 128,
                  "cols": 128, "q256": 1024, "grid": "E4M3", "family": "TESSERA_FP8"}]
        scheme = {"family": "TESSERA_FP8", "structure": "dense", "grid": "E4M3",
                  "body": "WINDOW", "plane": "CHANNEL", "q256": 1024,
                  "rows": 128, "columns": 128, "roles": [["o_proj", 128]], "wire_bytes": 8192}
        symbol, decoder, kind = "torch._scaled_mm", "torch_window", "dense"
    units = [role["tensor"].removesuffix(".weight") for role in roles]
    scope = {"target": target, "by_unit": {unit: context for unit in units}}
    scope["by_unit"]["model.embed_tokens"] = {**target, "structure": "dense"}
    assignment = {unit: {"data_type": "tessera", "tessera_format": FORMAT + ("@" + operator if operator else "")} for unit in units}
    assignment["model.embed_tokens"] = "BF16"
    assignment["__prismaquant__"] = {"tessera_serving_scope": scope}
    config = {"architectures": ["Lfm2MoeForCausalLM"], "model_type": "lfm2_moe",
              "quantization_config": {"quant_method": "tessera", "config_groups": {
                  "group_0": {"format": "TESSERA", "targets": [owner], "scheme": scheme}}}}
    manifest = {"modules": {owner: {"structure": structure, "family": "TESSERA_FP8",
                                   "grid": "E4M3", "q256": 1024, "roles": roles}}}
    if operator:
        config["quantization_config"]["quant_method"] = "tessera_activation_v1"
        scheme["activation_contract"] = manifest["modules"][owner]["activation_contract"] = operator
    if structure == "routed_moe":
        manifest["modules"][owner]["experts"] = 2
    binding = {"layer_config_json": _text(assignment), "config_json": _text(config),
               "manifest_json": _text(manifest)}
    build = {"layer_config_sha": _sha(binding["layer_config_json"]), **_scope_fields(scope)}
    model_dir = tmp_path / structure
    model_dir.mkdir()
    (model_dir / "config.json").write_text(binding["config_json"])
    (model_dir / "tessera_serving_manifest.json").write_text(binding["manifest_json"])
    (model_dir / "model.safetensors").write_bytes(b"fixture-weight-bytes")
    shipcard._write_weight_content_manifest(
        model_dir, shipcard.build_weight_content_manifest(model_dir),
    )
    module = owner + ".routed_experts" if kind == "moe" else owner
    census = {"schema": "tessera.serving.route_census/2", "checkpoint": "/model",
              "runtime": {"image": image, "execution_mode": "eager"}, "compiled": False,
              "env": {"TESSERA_SERVE_MODE": "resident"}, "device": {"capability": [12, 1]},
              "verdict": "served", "problems": [], "declared_name_mapping": None,
              "declared_names_mapped_to_module_space": False,
              "checkpoint_sidecars": {"config.json": _sha(binding["config_json"]),
                                      "tessera_serving_manifest.json": _sha(binding["manifest_json"])},
              "records": {}, "record_owner": {}}
    census["runtime_image_declaration"] = image_metadata.declared_reference(
        image, env={image_metadata.CENSUS_IMAGE_ENV: image,
                    image_metadata.CENSUS_DECLARATION_ENV: json.dumps(_launch(image))})
    census["checkpoint_identity"] = checkpoint_identity(model_dir)
    for phase, m in (("decode", 1), ("prefill", 64)):
        census["records"][phase] = {module: {"kind": kind, "policy": "TESSERA_FP8:resident",
                                            "symbol": symbol, "decoder": decoder,
                                            "contract": operator or "fp8_per_token_dynamic", "state": "served",
                                            "shape": f"M{m}:N128:K128"}}
        census["record_owner"][phase] = {module: owner}
    formats = {FAMILY: {"family": FAMILY, "kind": "tessera_wire", "grid": "E4M3",
                        "activation_contract": "fp8_per_token_dynamic",
                        "name_pattern": "TESSERA_E4M3_K1_R{k}", "reader_rate_range_q256": [256, 2048],
                        "residency_modes": ["resident", "streamed"]}}
    cells = [{"id": f"{structure}_{regime}", "platform": "sm_121", "family": FAMILY,
              "structure": structure, "regime": regime, "rungs_q256": [1024],
              "activation_contract": "fp8_per_token_dynamic", "route_status": "backed_with_serve_flag",
              "qualification": "device_qualified", "requires_plugin": "tessera", "predicates": [],
              "requires_serve_flags": ["TESSERA_SERVE_MODE=resident"],
              "executes": [{"symbol": symbol.split(":", 1)[0], "decoder": decoder}],
              "runtime": {"image": image, "execution_modes": ["eager"],
                          "vllm": "0.0.0+fixture", "torch": "0.0.0+fixture"},
              # Minimal v10 evidence for this synthetic binding fixture.
              # The installed-v12 regression below restores the real loader.
              "evidence": {"grade": "route_only", "kl": [],
                           "smoke": {"status": "not_recorded", "receipt": None,
                                     "attribution": "unattributed",
                                     "control": None, "record": None},
                           "artifact": None}}
             for regime in ("decode", "batch")]
    # This synthetic fixture deliberately stays v10; scoped membership
    # must preserve it while admitting the independently installed v12 table.
    block = {"schema": lane.LANE_ELIGIBILITY_SCHEMA_TESSERA_V10,
             "platforms": {"sm_121": {"backend": "cuda", "compute_capability": [12, 1],
                                      "serve_image": image,
                                      "executes": {FAMILY: "fp8_per_token_dynamic"}}},
             "structures": [structure], "regimes": ["decode", "batch"], "cells": cells}
    # No extension launch in this fixture (torch / vLLM symbols only), so no
    # lane row is needed for the reader to bind launches to.
    table = lane._parse_table(block, list(formats.values()), "fixture", "fixture", "fixture",
                              native_extensions=[])
    monkeypatch.setattr(receipt, "_current_scoped_contract", lambda: (table, formats), raising=False)
    return census, binding, build, model_dir, units


#: The pid of the fixture serve process that writes route traces.
SERVE_PID = 4242


def checkpoint_identity(model_dir):
    from prismaquant.checkpoint_identity import checkpoint_identity_from_snapshot

    return checkpoint_identity_from_snapshot(shipcard.snapshot_checkpoint_identity(model_dir))


def make(data):
    census, binding, build, model_dir, _units = data
    with shipcard.open_checkpoint_snapshot(model_dir) as snapshot:
        return tessera_shipcard.make_route_census_record(
            make_record=make_record, tool="test", route_records=census,
            layer_config_json=binding["layer_config_json"], build=build, model_dir=model_dir,
            checkpoint_snapshot=snapshot,
        )


def _fill_scoped_card_slots(path, data, owners, observed, *, route_census=None):
    from prismaquant import shipcard_slots as slots
    from tests.graph_receipt_fixtures import graph_fixture

    _, binding, build, root, _ = data
    card = shipcard.load_shipcard(path)
    sha = card["model_sha"]
    commit = "a" * 40

    def record(slot, metrics, **extra):
        record = slots.make_record(slot=slot, tool=extra.pop("tool", "fixture"), passed=True,
                                 model_sha=sha, metrics=metrics, git_commit=commit, **extra)
        record.update(slots._snapshot_digests(candidate_snapshot))
        return record

    candidate_snapshot = shipcard.snapshot_checkpoint_identity(root, card=card, require_serving_manifest=True)
    control_root = root.with_name(root.name + "-control")
    control_root.mkdir()
    (control_root / "config.json").write_text(binding["config_json"])
    (control_root / "model.safetensors").write_bytes(b"fixture-control-bytes")
    manifest = json.loads(binding["manifest_json"])
    control_roles = [
        {key: role[key] for key in ("tensor", "rows", "cols", "wire_bytes")}
        for module in manifest["modules"].values() for role in module["roles"]
    ]
    (control_root / "tessera_serving_manifest.json").write_text(json.dumps({
        "modules": {"control": {"grid": "E4M3", "q256": 1024, "roles": control_roles}}
    }, separators=(",", ":")))
    control_card = shipcard.open_shipcard(control_root, lane="tessera")
    control_snapshot = shipcard.snapshot_checkpoint_identity(
        control_root, card=control_card, require_serving_manifest=True)
    summary = candidate_snapshot["manifest_summary"]
    control_block = {"schema": "tessera.uniform_control.v1",
        "control": {"grid": "E4M3", "q256": 1024, "match": {
            "candidate_bits": summary["total_bits"], "control_bits": summary["total_bits"],
            "varying_params": summary["covered_source_params"], "max_relative_slack": [1, 1000]}},
        "verdict": {"metric": "kl_vs_bf16", "measured": True, "candidate": 0.125,
                    "control": 0.25, "candidate_over_control": 0.5, "beat_control": True}}
    manifest_binding = slots.build_uniform_control_manifest_binding(
        control_block, model_dir=root, control_model_dir=control_root,
        candidate_summary=summary, control_summary=control_snapshot["manifest_summary"],
        candidate_weight_content_sha256=candidate_snapshot["weight_content_sha256"],
        control_weight_content_sha256=control_snapshot["weight_content_sha256"])

    def serve_manifest(session):
        manifest = {
            "schema": "prismaquant.serve_manifest/1", "image": IMAGE, "gpu_name": "GB10",
            "gpu_uuid": "gpu-0", "gpu_count": 1, "driver_version": "595.84",
            "compute_capability": "12.1", "gpu_compute_capabilities": ["12.1"],
            "package_versions": {"vllm": "0.19.0"}, "vllm_compilation_provenance": {"source": "pinned"},
            "resident_extensions": ["tessera.so"], "residency_readable": True,
            "normalized_performance_argv": ["vllm", "serve", "<arm>"],
            "server_process_environment": {"values": {"OMP_NUM_THREADS": "1"}},
            "listener_binding": {"base_url": "http://127.0.0.1:8000",
                                 "launch_host": "127.0.0.1", "launch_port": 8000},
            "serve_session_id": session,
        }
        manifest["native_extension_status"] = list(slots.expected_native_extension_status(
            manifest["resident_extensions"]).values())
        manifest["performance_stack_fingerprint"] = slots._performance_stack_fingerprint(manifest)
        manifest["serve_fingerprint"] = slots._serve_manifest_fingerprint(manifest)
        return manifest

    candidate_serve = serve_manifest("candidate")
    control_serve = serve_manifest("control")
    gold = {"spec_decode_detected": False, "serve_fingerprint": candidate_serve["serve_fingerprint"],
            "extra": slots._snapshot_digests(candidate_snapshot)}
    metrics = {"kl_mean": 0.125, "n_positions": 64, "score_positions": "all",
               "teacher_payload_sha256": "e" * 64, "corpus_sha256": "f" * 64,
               "serve_manifest": candidate_serve,
               "performance_stack_fingerprint": candidate_serve["performance_stack_fingerprint"]}
    candidate = record("gold.kl", metrics, **gold)
    control = {**candidate, **slots._snapshot_digests(control_snapshot),
               "model_sha": control_snapshot["model_sha"], "serve_fingerprint": control_serve["serve_fingerprint"],
               "metrics": {**metrics, "kl_mean": 0.25, "serve_manifest": control_serve}}
    checks = {name: {"passed": True} for name in ("serve_ready", "generation_sanity", "mtp_acceptance")}
    checks["perplexity"] = {"passed": True, "perplexity": 8.33, "mean_nll_per_tok": 2.12,
                            "max_nll_per_tok": 4.5, "n_tokens": 64, "spec_decode_detected": False}
    checks["boundary_behavior"] = {"passed": True, "endpoint": slots.BOUNDARY_ENDPOINT,
                                  "request_schema": slots.BOUNDARY_REQUEST_SCHEMA,
                                  "response_schema": slots.BOUNDARY_RESPONSE_SCHEMA,
                                  "n_generations": 6, "n_defects": 0, "temperature": 1.0}
    thresholds = {name: getattr(slots, f"DEFAULT_{name.upper()}") for name in (
        "max_ppl", "max_mean_nll", "max_p99_nll", "min_gen_len", "min_mtp_accept_p0",
        "max_boundary_defects", "boundary_temperature", "boundary_max_tokens", "boundary_reps")}
    trace = {"schema": "tessera.route_trace/1", "identity_version": 1, "rank": 0, "world_size": 1, "pid": SERVE_PID,
             "rank_source": "torch.distributed", "rank_conflict": None, "platform": "sm_121",
             "entries": [{**observed, "shape": "M1:N128:K128", "launches": len(owners),
                          "modules": len(owners), "module_names": sorted(owners), "unnamed_modules": 0,
                          "dispatches_without_prefix": 0}]}
    card["slots"].update({
        "native_export.eager": record("native_export.eager", {
            "arm": "eager", "enforce_eager": True, "generated_chars": 128, "max_new_tokens": 16}),
        "native_export.graph": graph_fixture(root, model_sha=sha)[0],
        "gold.kl": candidate,
        "gold.ppl": record("gold.ppl", {"ppl": 8.33, "n_tokens_scored": 64}, **gold),
        "ship_gate": record("ship_gate", checks, tool="validate_quantized_model.py", extra={
            "base_url": "http://127.0.0.1:8000", "served_model_name": "fixture",
            "model_sha_source": str(root), "thresholds": thresholds}),
        "route.census": make(data) if route_census is None else route_census,
        "route.trace": tessera_shipcard.make_route_trace_record(
            make_record=slots.make_record, tool="fixture", checkpoint_identity=checkpoint_identity(root),
            serve_pids=[SERVE_PID], traces=[("rank0", trace)], expected_ranks=1,
            config_json=binding["config_json"], build=build),
        "uniform_control": slots.make_uniform_control_record(
            tool="fixture", model_sha=sha, control_arm=control, gold_metric_key="kl_mean",
            control_block=control_block, manifest_binding=manifest_binding),
    })
    shipcard.write_shipcard(path, card)
