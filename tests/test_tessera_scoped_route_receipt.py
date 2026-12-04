"""Producer-shaped census v2 remains bound to price, artifact and actual runtime."""
from copy import deepcopy
import hashlib
import json
import shutil

import pytest

from prismaquant import lane_eligibility as lane
from prismaquant import shipcard
from prismaquant import tessera_route_receipt as receipt
from prismaquant import tessera_shipcard
from prismaquant.digests import canonical_json_bytes, canonical_json_sha256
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


def _evidence_path(root, digest):
    return root / f"shipcard.route-census-{digest}.json"


def _changed_census(data, record, census):
    path = _evidence_path(data[3], record["census_evidence_sha256"])
    evidence = json.loads(path.read_bytes())
    evidence["census"] = census
    raw = canonical_json_bytes(evidence, where="fixture evidence")
    digest = hashlib.sha256(raw).hexdigest()
    _evidence_path(data[3], digest).write_bytes(raw)
    return {**record, "census_evidence_sha256": digest}


def _launch(image):
    """The launcher record Tessera's resolver emits for ``image`` pinned and
    present, typed here; test_the_typed_launch_record_is_the_producers checks it."""
    return {"schema": "tessera.runtime_image/1", "requested": image,
            "requested_tag": None, "pinned": image, "required": image,
            "gated": True, "present": True, "repo_digests": [image],
            "resolved_digest": image.rsplit("@", 1)[1], "resolved_reference": image,
            "local_id": "fixture", "refused": False, "reason": "pinned", "fix": None}


def fixture(tmp_path, monkeypatch, *, structure="routed_moe", owner=None):
    owner = owner or (OWNER if structure == "routed_moe" else "model.layers.0.self_attn.o_proj")
    target = {"platform": "sm_121", "runtime_image": IMAGE,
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
    assignment = {unit: {"data_type": "tessera", "tessera_format": FORMAT} for unit in units}
    assignment["model.embed_tokens"] = "BF16"
    assignment["__prismaquant__"] = {"tessera_serving_scope": scope}
    config = {"architectures": ["Lfm2MoeForCausalLM"], "model_type": "lfm2_moe",
              "quantization_config": {"quant_method": "tessera", "config_groups": {
                  "group_0": {"format": "TESSERA", "targets": [owner], "scheme": scheme}}}}
    manifest = {"modules": {owner: {"structure": structure, "family": "TESSERA_FP8",
                                   "grid": "E4M3", "q256": 1024, "roles": roles}}}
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
    module = owner + ".routed_experts" if kind == "moe" else owner
    census = {"schema": "tessera.serving.route_census/2", "checkpoint": "/model",
              "runtime": {"image": IMAGE, "execution_mode": "eager"}, "compiled": False,
              "env": {"TESSERA_SERVE_MODE": "resident"}, "device": {"capability": [12, 1]},
              "verdict": "served", "problems": [], "declared_name_mapping": None,
              "declared_names_mapped_to_module_space": False,
              "checkpoint_sidecars": {"config.json": _sha(binding["config_json"]),
                                      "tessera_serving_manifest.json": _sha(binding["manifest_json"])},
              "records": {}, "record_owner": {}}
    census["runtime_image_declaration"] = image_metadata.declared_reference(
        IMAGE, env={image_metadata.CENSUS_IMAGE_ENV: IMAGE,
                    image_metadata.CENSUS_DECLARATION_ENV: json.dumps(_launch(IMAGE))})
    for phase, m in (("decode", 1), ("prefill", 64)):
        census["records"][phase] = {module: {"kind": kind, "policy": "TESSERA_FP8:resident",
                                            "symbol": symbol, "decoder": decoder,
                                            "contract": "fp8_per_token_dynamic", "state": "served",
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
              "runtime": {"image": IMAGE, "execution_modes": ["eager"],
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
                                      "serve_image": IMAGE,
                                      "executes": {FAMILY: "fp8_per_token_dynamic"}}},
             "structures": [structure], "regimes": ["decode", "batch"], "cells": cells}
    # No extension launch in this fixture (torch / vLLM symbols only), so no
    # lane row is needed for the reader to bind launches to.
    table = lane._parse_table(block, list(formats.values()), "fixture", "fixture", "fixture",
                              native_extensions=[])
    monkeypatch.setattr(receipt, "_current_scoped_contract", lambda: (table, formats), raising=False)
    return census, binding, build, model_dir, units


def make(data):
    census, binding, build, model_dir, _units = data
    return tessera_shipcard.make_route_census_record(
        make_record=make_record, tool="test", model_sha=shipcard.compute_model_sha(model_dir),
        route_records=census, priced_routes=[], substitute_decoders=[],
        layer_config_json=binding["layer_config_json"], build=build, model_dir=model_dir)


@pytest.mark.parametrize("alias", ["lm_head", "language_model.lm_head", "both", "dual-context", "wrong-context"])
def test_glm_checkpoint_head_resolves_unique_price_key(tmp_path, monkeypatch, alias):
    owner = "language_model.lm_head"
    data = fixture(tmp_path, monkeypatch, structure="dense", owner=owner)
    census, binding, build, root, _ = data
    config, manifest, recipe = (json.loads(binding[key]) for key in
                                ("config_json", "manifest_json", "layer_config_json"))
    config.update(architectures=["Glm5NextForConditionalGeneration"], model_type="glm5_next")
    manifest["modules"][owner]["roles"][0]["tensor"] = "lm_head.weight"
    for key, filename, payload in (("config_json", "config.json", config),
                                    ("manifest_json", "tessera_serving_manifest.json", manifest)):
        binding[key] = _text(payload)
        (root / filename).write_text(binding[key])
        census["checkpoint_sidecars"][filename] = _sha(binding[key])
    scope = recipe["__prismaquant__"]["tessera_serving_scope"]
    if alias == "lm_head":
        recipe[alias] = recipe.pop(owner)
        scope["by_unit"][alias] = scope["by_unit"].pop(owner)
    elif alias == "both":
        recipe["lm_head"] = "BF16"
    binding["layer_config_json"] = _text(recipe)
    build.update(layer_config_sha=_sha(binding["layer_config_json"]), **_scope_fields(scope))
    if alias == "both":
        with pytest.raises(receipt.TesseraRouteReceiptError, match="ambiguous output head aliases"):
            make(data)
        return
    record = make(data)
    assert record["passed"] and record["served_routes"] == ["TESSERA_FP8"]
    assert tessera_shipcard.verify_route_census_record(
        "route.census", record, card={"build": build}, model_dir=root) == []
    if alias in ("dual-context", "wrong-context"):
        contexts = scope["by_unit"]
        contexts["lm_head"] = contexts[owner] | {"residency": "streamed"}
        if alias == "wrong-context":
            contexts.pop(owner)
        binding["layer_config_json"] = _text(recipe)
        build.update(layer_config_sha=_sha(binding["layer_config_json"]), **_scope_fields(scope))
        raw = canonical_json_bytes(
            {"census": census, "layer_config_json": binding["layer_config_json"]}, where="fixture evidence")
        digest = hashlib.sha256(raw).hexdigest()
        _evidence_path(root, digest).write_bytes(raw)
        problems = tessera_shipcard.verify_route_census_record(
            "route.census", record | {"census_evidence_sha256": digest},
            card={"build": build}, model_dir=root)
        with pytest.raises(receipt.TesseraRouteReceiptError, match="output head.*context"):
            make(data)
        assert any("output head" in problem and "context" in problem for problem in problems)


@pytest.mark.parametrize("operation", ["fill", "replay"])
def test_glm_head_price_requires_head_owner(tmp_path, monkeypatch, operation):
    owner = "model.layers.0.self_attn.o_proj"
    head = "language_model.lm_head"
    data = fixture(tmp_path, monkeypatch, structure="dense", owner=owner)
    census, binding, build, root, _ = data
    config, manifest, recipe = (json.loads(binding[key]) for key in
                                ("config_json", "manifest_json", "layer_config_json"))
    config.update(architectures=["Glm5NextForConditionalGeneration"], model_type="glm5_next")
    config["quantization_config"]["config_groups"]["group_0"]["scheme"]["roles"] = [["lm_head", 128]]
    manifest["modules"][owner]["roles"][0].update(tensor="lm_head.weight", role="lm_head")
    for filename, payload in (("config.json", config), ("tessera_serving_manifest.json", manifest)):
        text = _text(payload)
        (root / filename).write_text(text)
        census["checkpoint_sidecars"][filename] = _sha(text)
    scope = recipe["__prismaquant__"]["tessera_serving_scope"]
    recipe[head] = recipe.pop(owner)
    scope["by_unit"][head] = scope["by_unit"].pop(owner)
    binding["layer_config_json"] = _text(recipe)
    build.update(layer_config_sha=_sha(binding["layer_config_json"]), **_scope_fields(scope))
    if operation == "fill":
        with pytest.raises(receipt.TesseraRouteReceiptError, match="output head owner"):
            make(data)
    else:
        raw = canonical_json_bytes(
            {"census": census, "layer_config_json": binding["layer_config_json"]}, where="fixture evidence")
        digest = hashlib.sha256(raw).hexdigest()
        _evidence_path(root, digest).write_bytes(raw)
        problems = tessera_shipcard.verify_route_census_record(
            "route.census", {"passed": True, "census_evidence_sha256": digest},
            card={"build": build}, model_dir=root)
        assert any("output head owner" in problem for problem in problems)


def scoped_moe_fixture(tmp_path, monkeypatch):
    from prismaquant.tessera_serving_scope import ServingTarget, scope_provenance

    census, binding, build, root, _ = fixture(tmp_path, monkeypatch)
    target = ServingTarget(platform="sm_121", runtime_image=IMAGE,
                           execution_mode="eager", residency="resident")
    names = [f"model.layers.{layer}.feed_forward.experts.{expert}.{proj}"
             for layer in range(40) for expert in range(257)
             for proj in ("gate_proj", "up_proj", "down_proj")]
    assert len(names) == 30840
    scope = scope_provenance(target, dict.fromkeys(names, target.context("routed_moe")))
    config, manifest = json.loads(binding["config_json"]), json.loads(binding["manifest_json"])
    group = config["quantization_config"]["config_groups"]["group_0"]
    owners = [f"model.layers.{layer}.feed_forward.experts" for layer in range(40)]
    group["targets"], group["scheme"]["experts"] = owners, 257
    prototype = manifest["modules"][OWNER]
    roles = [role for role in prototype["roles"] if role["expert"] == 0]
    manifest["modules"] = {owner: {**prototype, "experts": 257, "roles": []} for owner in owners}
    for owner in owners:
        for expert in range(257):
            for role in roles:
                source = f"{owner}.{expert}.{role['role']}.weight"
                manifest["modules"][owner]["roles"].append({
                    **role, "tensor": source, "source_tensor": source, "expert": expert,
                    "source_slice": {**role["source_slice"], "expert": expert},
                })
    for phase, records in census["records"].items():
        observed = records.pop(OWNER + ".routed_experts")
        census["records"][phase] = {owner + ".routed_experts": observed for owner in owners}
        census["record_owner"][phase] = {owner + ".routed_experts": owner for owner in owners}
    allocation = dict.fromkeys(names, {"data_type": "tessera", "tessera_format": FORMAT})
    allocation["__prismaquant__"] = {"tessera_serving_scope": scope}
    binding["layer_config_json"] = _text(allocation)
    for doc, key, name in ((config, "config_json", "config.json"),
                           (manifest, "manifest_json", "tessera_serving_manifest.json")):
        binding[key] = _text(doc)
        (root / name).write_text(binding[key])
        census["checkpoint_sidecars"][name] = _sha(binding[key])
    build.update(_scope_fields(scope), layer_config_sha=_sha(binding["layer_config_json"]),
                 route_histogram={"schema": shipcard.ROUTE_HISTOGRAM_SCHEMA, "units_total": len(names),
                                  "route_status_counts": {"backed_with_serve_flag": len(names)},
                                  "activation_contracts": {}})
    return (census, binding, build, root, names), owners, observed


def _fill_scoped_card_slots(path, data, owners, observed):
    from prismaquant import shipcard_slots as slots
    from tests.graph_receipt_fixtures import graph_fixture

    _, binding, build, root, _ = data
    card = shipcard.load_shipcard(path)
    sha = card["model_sha"]
    commit = "a" * 40

    def record(slot, metrics, **extra):
        return slots.make_record(slot=slot, tool=extra.pop("tool", "fixture"), passed=True,
                                 model_sha=sha, metrics=metrics, git_commit=commit, **extra)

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
    trace = {"schema": "tessera.route_trace/1", "identity_version": 1, "rank": 0, "world_size": 1,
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
        "route.census": make(data),
        "route.trace": tessera_shipcard.make_route_trace_record(
            make_record=slots.make_record, tool="fixture", model_sha=sha, traces=[("rank0", trace)], expected_ranks=1,
            config_json=binding["config_json"], build=build),
        "uniform_control": slots.make_uniform_control_record(
            tool="fixture", model_sha=sha, control_arm=control, gold_metric_key="kl_mean",
            control_block=control_block, manifest_binding=manifest_binding),
    })
    shipcard.write_shipcard(path, card)


def test_09_open_scoped_moe(tmp_path, monkeypatch):
    data, owners, observed = scoped_moe_fixture(tmp_path, monkeypatch)
    _, _, build, root, names = data
    path = root / "shipcard.json"
    shipcard.open_shipcard(root, build=build, lane="tessera")
    _fill_scoped_card_slots(path, data, owners, observed)
    card = shipcard.load_shipcard(path)
    assert len(card["slots"]) == 8 and all(card["slots"].values())
    assert path.stat().st_size == 262144
    assert shipcard.verify(card, model_dir=root) == []

    record = card["slots"]["route.census"]
    evidence = json.loads(_evidence_path(root, record["census_evidence_sha256"]).read_bytes())
    allocation = json.loads(evidence["layer_config_json"])
    context = allocation["__prismaquant__"]["tessera_serving_scope"]["by_unit"][names[0]]
    context["runtime_image"] = context["runtime_image"][:-1] + "b"
    evidence["layer_config_json"] = _text(allocation)
    card["build"]["layer_config_sha"] = _sha(evidence["layer_config_json"])
    changed = canonical_json_bytes(evidence, where="changed scope evidence")
    digest = hashlib.sha256(changed).hexdigest()
    _evidence_path(root, digest).write_bytes(changed)
    record["census_evidence_sha256"] = digest
    problems = shipcard.verify(card, model_dir=root, required=["route.census"])
    assert any("serving scope differs" in problem for problem in problems)


@pytest.mark.parametrize("mutation,reason", [
    ("census", "evidence digest differs"),
    ("artifact", "artifact changed since"),
])
def test_compact_shipcard_rejects_changed_inputs(tmp_path, monkeypatch, mutation, reason):
    data = fixture(tmp_path, monkeypatch)
    _, _, build, root, _ = data
    shipcard.open_shipcard(root, build=build, lane="tessera")
    record = make(data)
    shipcard.fill_slot(root / "shipcard.json", "route.census", record)
    card = shipcard.load_shipcard(root / "shipcard.json")
    assert not tessera_shipcard.verify_route_census_record("route.census", record, card=card, model_dir=root)
    path = _evidence_path(root, record["census_evidence_sha256"])
    if mutation == "census":
        path.write_bytes(path.read_bytes().replace(b'"/model"', b'"/m0del"', 1))
    else:
        root = shutil.copytree(root, tmp_path / "different-checkpoint")
        (root / "model.safetensors").write_bytes(b"changed-weight-bytes")
        (root / "shipcard.json").unlink()
        (root / shipcard.WEIGHT_CONTENT_MANIFEST_FILENAME).unlink()
        shipcard.open_shipcard(root, build=build, lane="tessera")
    assert any(reason in problem for problem in shipcard.verify(card, model_dir=root, required=["route.census"]))


def test_external_card_preserves_canonical_census_evidence(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch)
    census, _, build, root, _ = data
    canonical = root / "shipcard.json"
    external = tmp_path / "draft.json"
    shipcard.open_shipcard(root, build=build, lane="tessera")
    first = make(data)
    shipcard.fill_slot(canonical, "route.census", first)
    shipcard.open_shipcard(root, build=build, lane="tessera", shipcard_path=external)
    census["checkpoint"] = "/other-mount/same-checkpoint"
    second = make(data)
    shipcard.fill_slot(external, "route.census", second)
    assert first["census_evidence_sha256"] != second["census_evidence_sha256"]
    assert first["model_sha"] == second["model_sha"]
    for path, record in ((canonical, first), (external, second)):
        assert not tessera_shipcard.verify_route_census_record(
            "route.census", record, card=shipcard.load_shipcard(path), model_dir=root)


def test_the_typed_launch_record_is_the_producers():
    """The census fixture types Tessera's launcher record; the producer emits it.

    Where Tessera's serving package is installed beside the tests (never from
    production), its resolver runs on the same pinned, present image, and its
    launcher export must declare the same reference the fixture declares.
    """
    runtime_image = pytest.importorskip("tessera.serving.runtime_image")
    launch = runtime_image.resolve(
        IMAGE, contract={"versions": {"default_serve_image": IMAGE}},
        inspector=lambda _: {"present": True, "repo_digests": [IMAGE], "local_id": "fixture"})
    assert launch == _launch(IMAGE)
    typed = {image_metadata.CENSUS_IMAGE_ENV: IMAGE,
             image_metadata.CENSUS_DECLARATION_ENV: json.dumps(_launch(IMAGE))}
    assert (image_metadata.declared_reference(IMAGE, env=runtime_image.container_env(launch))
            == image_metadata.declared_reference(IMAGE, env=typed))


@pytest.mark.parametrize("structure", ["dense", "routed_moe"])
def test_raw_v2_positive_retains_runtime_phase_owner_and_exact_price(tmp_path, monkeypatch, structure):
    data = fixture(tmp_path, monkeypatch, structure=structure)
    record = make(data)
    assert record["passed"] is True
    raw = _evidence_path(data[3], record["census_evidence_sha256"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == record["census_evidence_sha256"]
    assert json.loads(raw) == {"census": data[0], "layer_config_json": data[1]["layer_config_json"]}
    if structure == "routed_moe":
        assert record["served_decoders"] == ["torch_materialize_stock"]
        assert ":TRITON" in next(iter(data[0]["records"]["decode"].values()))["symbol"]
    assert tessera_shipcard.verify_route_census_record("route.census", record,
        card={"build": data[2]}, model_dir=data[3]) == []


@pytest.mark.parametrize("owner", ["model.layers.0.self_attn.o_proj", "lm_head"])
def test_installed_v12_scoped_census_fill_and_replay(tmp_path, monkeypatch, owner):
    """Use the exact installed table, not a v10 stand-in, for the v2 policy."""
    loader = receipt._current_scoped_contract
    table, _formats = loader()
    assert table.schema == lane.LANE_ELIGIBILITY_SCHEMA_TESSERA_V12
    cell = next(c for c in table.cells
                if c.id == "tessera_e4m3_k1_dense_sm121_decode")
    monkeypatch.setitem(globals(), "IMAGE", cell.runtime_image)
    data = fixture(tmp_path, monkeypatch, structure="dense", owner=owner)
    # A valid census must name this installed cell's published launches,
    # not the synthetic v10 fixture's torch_window stand-in.
    for phase, regime in (("decode", "decode"), ("prefill", "batch")):
        published = next(c for c in table.cells
                         if c.family == FAMILY and c.structure == "dense"
                         and c.regime == regime and c.runtime_image == IMAGE
                         and 1024 in c.rungs_q256)
        symbol, decoder = published.executes[0]
        for observation in data[0]["records"][phase].values():
            observation.update(symbol=symbol, decoder=decoder)
    # The fixture creates only artifact/census inputs. Restore the real
    # contract loader before exercising production fill and replay.
    monkeypatch.setattr(receipt, "_current_scoped_contract", loader)
    _check_census_tp_world(data)


def _check_census_tp_world(data):
    from tessera.serving.census import rank_census_record

    census, binding, build, root, _ = data
    recipe = json.loads(binding["layer_config_json"])
    scope = recipe["__prismaquant__"]["tessera_serving_scope"]
    check = tessera_shipcard.verify_route_census_record

    def world(size):
        return census | {
            "topology": {"observed_world_size": size, "requested_tensor_parallel_size": size},
            "ranks": [rank_census_record(rank=rank, world_size=size, node="fixture",
                        platform_token="sm_121", runtime_image=IMAGE, histogram={}, records=census["records"])
                      for rank in range(size)],
        }

    def bind(tp):
        scope["tp_degree"] = tp
        binding["layer_config_json"] = _text(recipe)
        build.update(layer_config_sha=_sha(binding["layer_config_json"]), **_scope_fields(scope))

    for tp in (1, 2):
        bind(tp)
        valid = world(tp)
        record = make((valid, *data[1:]))
        assert record["passed"] and record["served_routes"] == ["TESSERA_FP8"]
        assert check("route.census", record, card={"build": build}, model_dir=root) == []
    for bad in (world(1), world(4), census, valid | {"ranks": valid["ranks"][:-1]},
                valid | {"ranks": valid["ranks"][:-1] + valid["ranks"][:1]}):
        with pytest.raises(receipt.TesseraRouteReceiptError, match="census TP"):
            make((bad, *data[1:]))
        changed = _changed_census(data, record, bad)
        assert any("census TP" in problem for problem in check(
            "route.census", changed, card={"build": build}, model_dir=root))

    bind(4)
    with pytest.raises(receipt.TesseraRouteReceiptError, match="tp4_unattested"):
        make((world(4), *data[1:]))
    raw = canonical_json_bytes({"census": world(4), "layer_config_json": binding["layer_config_json"]},
                               where="TP4 receipt")
    digest = hashlib.sha256(raw).hexdigest()
    _evidence_path(root, digest).write_bytes(raw)
    problems = check("route.census", record | {"census_evidence_sha256": digest},
                     card={"build": build}, model_dir=root)
    assert any("tp4_unattested" in problem for problem in problems), problems


@pytest.mark.parametrize("operation", ["fill", "replay"])
@pytest.mark.parametrize("mutation", [
    "missing", "empty", "nonobject", "schema", "source", "env", "image",
    "record_missing", "record_nonobject", "record_schema", "refused", "refused_missing",
    "refused_nonbool", "resolved_reference", "repo_digests", "digests_missing",
    "digests_string", "digests_nonstring",
])
def test_runtime_declaration_refuses_at_fill_and_publication(tmp_path, monkeypatch, operation, mutation):
    data = fixture(tmp_path, monkeypatch, structure="dense")
    record = make(data)
    raw = data[0]
    declaration = raw["runtime_image_declaration"]
    launch = declaration["record"]
    other_image = IMAGE.replace("a" * 64, "b" * 64)
    if mutation == "missing": del raw["runtime_image_declaration"]
    elif mutation == "empty": raw["runtime_image_declaration"] = {}
    elif mutation == "nonobject": raw["runtime_image_declaration"] = []
    elif mutation == "schema": declaration["schema"] = "unsupported/99"
    elif mutation == "source": declaration["source"] = "operator_asserted"
    elif mutation == "env": declaration["env"] = []
    elif mutation == "image": declaration["image"] = other_image
    elif mutation == "record_missing": del declaration["record"]
    elif mutation == "record_nonobject": declaration["record"] = []
    elif mutation == "record_schema": launch["schema"] = "unsupported/99"
    elif mutation == "refused": launch["refused"] = True
    elif mutation == "refused_missing": del launch["refused"]
    elif mutation == "refused_nonbool": launch["refused"] = 0
    elif mutation == "resolved_reference": launch["resolved_reference"] = other_image
    elif mutation == "repo_digests": launch["repo_digests"] = [other_image]
    elif mutation == "digests_missing": del launch["repo_digests"]
    elif mutation == "digests_string": launch["repo_digests"] = IMAGE
    elif mutation == "digests_nonstring": launch["repo_digests"].append(None)
    if operation == "fill":
        with pytest.raises(receipt.TesseraRouteReceiptError, match="image.declaration"):
            make(data)
    else:
        record = _changed_census(data, record, raw)
        problems = tessera_shipcard.verify_route_census_record("route.census", record,
            card={"build": data[2]}, model_dir=data[3])
        assert problems and "image_declaration" in " ".join(problems)
    if mutation == "missing" and operation == "replay":
        assert "legacy" in " ".join(problems)


def test_runtime_declaration_replay_uses_carried_evidence_and_manifest_identity(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch, structure="dense")
    declaration = data[0]["runtime_image_declaration"]
    declaration["record"]["local_id"] = "another-daemon-config-digest"
    declaration["record"]["repo_digests"].append("mirror/runtime@sha256:" + "b" * 64)
    monkeypatch.setenv(image_metadata.CENSUS_IMAGE_ENV, "wrong-host-image")
    monkeypatch.setenv(image_metadata.CENSUS_DECLARATION_ENV, "not-json")
    record = make(data)
    assert record["passed"] is True
    assert tessera_shipcard.verify_route_census_record("route.census", record,
        card={"build": data[2]}, model_dir=data[3]) == []


@pytest.mark.parametrize("mutation", ["missing_image", "wrong_image", "wrong_mode", "compiled_disagrees",
    "wrong_residency", "wrong_platform", "missing_phase", "extra_phase", "missing_owner", "extra_owner",
    "forged_owner", "wrong_kind", "wrong_policy", "wrong_decoder", "wrong_symbol", "wrong_activation",
    "wrong_state", "missing_seal", "wrong_seal", "failed_verdict", "malformed_shape", "wrong_regime",
    "nonidentity_mapping"])
def test_raw_v2_refuses_unbound_or_contradictory_observations(tmp_path, monkeypatch, mutation):
    data = fixture(tmp_path, monkeypatch)
    raw = data[0]
    row = next(iter(raw["records"]["decode"].values()))
    if mutation == "missing_image": del raw["runtime"]["image"]
    elif mutation == "wrong_image": raw["runtime"]["image"] = IMAGE.replace("a" * 64, "b" * 64)
    elif mutation == "wrong_mode": raw["runtime"]["execution_mode"] = "compiled"
    elif mutation == "compiled_disagrees": raw["compiled"] = True
    elif mutation == "wrong_residency": raw["env"]["TESSERA_SERVE_MODE"] = "streamed"
    elif mutation == "wrong_platform": raw["device"]["capability"] = [9, 0]
    elif mutation == "missing_phase": del raw["records"]["prefill"]
    elif mutation == "extra_phase": raw["records"]["unknown"] = {}
    elif mutation == "missing_owner": raw["records"]["decode"] = {}
    elif mutation == "extra_owner": raw["records"]["decode"]["unexpected"] = deepcopy(row)
    elif mutation == "forged_owner": raw["record_owner"]["decode"][OWNER + ".routed_experts"] = "forged"
    elif mutation == "wrong_kind": row["kind"] = "fp8"
    elif mutation == "wrong_policy": row["policy"] = "TESSERA_FP8:streamed"
    elif mutation == "wrong_decoder": row["decoder"] = "unpublished"
    elif mutation == "wrong_symbol": row["symbol"] = "torch.mm"
    elif mutation == "wrong_activation": row["contract"] = "other"
    elif mutation == "wrong_state": row["state"] = "prepared"
    elif mutation == "missing_seal": del raw["checkpoint_sidecars"]
    elif mutation == "wrong_seal": raw["checkpoint_sidecars"]["config.json"] = "0" * 64
    elif mutation == "failed_verdict": raw["verdict"] = "REFUSED"
    elif mutation == "malformed_shape": row["shape"] = "1:128:128"
    elif mutation == "wrong_regime": row["shape"] = "M2:N128:K128"
    elif mutation == "nonidentity_mapping":
        raw["declared_name_mapping"] = {OWNER: "new_owner"}
        raw["declared_names_mapped_to_module_space"] = True
    with pytest.raises(receipt.TesseraRouteReceiptError): make(data)


@pytest.mark.parametrize("mutation", ["recipe", "target", "structure", "projection", "price_rung",
                                      "missing_build", "sidecar_on_disk"])
def test_independent_build_and_artifact_anchors_reject_rewritten_binding(tmp_path, monkeypatch, mutation):
    data = fixture(tmp_path, monkeypatch)
    census, binding, build, model_dir, units = data
    if mutation == "recipe": binding["layer_config_json"] += " "
    elif mutation == "target": build["tessera_serving_target"] = {}
    elif mutation in {"structure", "price_rung"}:
        recipe = json.loads(binding["layer_config_json"])
        if mutation == "structure": recipe["__prismaquant__"]["tessera_serving_scope"]["by_unit"][units[0]]["structure"] = "dense"
        else: recipe[units[0]] = {"data_type": "tessera", "tessera_format": "TESSERA_E4M3_K1_R1025"}
        binding["layer_config_json"] = _text(recipe)
        build["layer_config_sha"] = _sha(binding["layer_config_json"])
        build.update(_scope_fields(recipe["__prismaquant__"]["tessera_serving_scope"]))
    elif mutation == "projection":
        manifest = json.loads(binding["manifest_json"])
        manifest["modules"][OWNER]["roles"][0]["source_tensor"] = "forged.weight"
        binding["manifest_json"] = _text(manifest)
        census["checkpoint_sidecars"]["tessera_serving_manifest.json"] = _sha(binding["manifest_json"])
        (model_dir / "tessera_serving_manifest.json").write_text(binding["manifest_json"])
    elif mutation == "missing_build": build.clear()
    elif mutation == "sidecar_on_disk": (model_dir / "config.json").write_text("{}")
    with pytest.raises(receipt.TesseraRouteReceiptError): make(data)


def test_offline_replay_rejects_edited_scope_raw_record_and_stale_verdict(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch)
    record = make(data)
    data[0]["runtime"]["image"] = "example/other@sha256:" + "b" * 64
    changed = _changed_census(data, record, data[0])
    problems = tessera_shipcard.verify_route_census_record("route.census", changed,
        card={"build": data[2]}, model_dir=data[3])
    assert any("runtime image/execution disagrees" in problem for problem in problems)
    record["scoped_verdict_sha256"] = "0" * 64
    problems = tessera_shipcard.verify_route_census_record("route.census", record,
        card={"build": data[2]}, model_dir=data[3])
    assert any("verdict differs" in problem for problem in problems)


def test_dense_undeclared_materialized_fallback_is_not_moe_permission(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch, structure="dense")
    for rows in data[0]["records"].values(): next(iter(rows.values()))["decoder"] = "torch_materialize_stock"
    with pytest.raises(receipt.TesseraRouteReceiptError): make(data)


def test_legacy_flat_parser_never_discards_explicit_runtime_context():
    with pytest.raises(receipt.TesseraRouteReceiptError, match="scope|runtime"):
        receipt.parse_route_records([{"route": "TESSERA_FP8", "decoder": "torch_window",
                                      "runtime_image": IMAGE, "execution_mode": "eager"}])


def test_scoped_shipcard_refuses_a_legacy_flat_census_without_changes(tmp_path, monkeypatch):
    _, binding, build, model_dir, _ = fixture(tmp_path, monkeypatch)
    records = [{"route": "TESSERA_FP8", "decoder": "native"}]
    before = deepcopy((records, binding, build))
    files = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(receipt.TesseraRouteReceiptError) as error:
        tessera_shipcard.make_route_census_record(
            make_record=make_record, tool="test", model_sha="fixture",
            route_records=records, build=build, model_dir=model_dir)
    assert str(error.value) == "scoped artifact cannot fill route.census from an unbound legacy flat list"
    assert (records, binding, build) == before
    assert {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == files


def test_scoped_card_cannot_replay_flat_legacy_receipt(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch)
    # A historical flat receipt: filled where no current scoped table existed
    # to refuse it (fill applies the same rule as verify, #214), then carried
    # onto a scoped card.
    with monkeypatch.context() as historical:
        def absent():
            raise ModuleNotFoundError("No module named 'tessera'", name="tessera")
        historical.setattr(receipt, "_current_scoped_contract", absent)
        legacy = tessera_shipcard.make_route_census_record(
            make_record=make_record, tool="legacy", model_sha="fixture",
            priced_routes=["TESSERA_FP8"], route_records=[{"route": "TESSERA_FP8", "decoder": "native"}],
            substitute_decoders=["fallback"])
        old_build = {"tessera_serving_scope": {}}
        with pytest.raises(receipt.TesseraRouteReceiptError, match="embedded Tessera serving scope"):
            tessera_shipcard.make_route_census_record(
                make_record=make_record, tool="legacy", model_sha="fixture", build=old_build,
                priced_routes=["TESSERA_FP8"], route_records=[{"route": "TESSERA_FP8", "decoder": "native"}],
                substitute_decoders=["fallback"])
        assert "embedded Tessera serving scope" in tessera_shipcard.verify_route_census_record(
            "route.census", legacy, card={"build": old_build})[0]
    assert tessera_shipcard.verify_route_census_record("route.census", legacy, card={"build": data[2]})
    # Filling that same flat list where the scoped table IS current refuses
    # by name, before any card sees it.
    with pytest.raises(receipt.TesseraRouteReceiptError, match="cannot attest an unbound legacy flat census"):
        tessera_shipcard.make_route_census_record(
            make_record=make_record, tool="legacy", model_sha="fixture",
            priced_routes=["TESSERA_FP8"], route_records=[{"route": "TESSERA_FP8", "decoder": "native"}],
            substitute_decoders=["fallback"])


def test_scoped_verification_requires_independent_artifact_files(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch)
    record = make(data)
    assert tessera_shipcard.verify_route_census_record("route.census", record, card={"build": data[2]})


def test_missing_packaged_contract_is_typed_refusal(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch)
    def unavailable():
        raise ModuleNotFoundError("no packaged Tessera")
    monkeypatch.setattr(receipt, "_current_scoped_contract", unavailable)
    with pytest.raises(receipt.TesseraRouteReceiptError, match="packaged Tessera"):
        make(data)


@pytest.mark.parametrize("missing_recipe", [False, True])
def test_cli_retains_full_v2_and_replays_against_card_and_model(tmp_path, monkeypatch, missing_recipe):
    from prismaquant.shipcard_cli import main
    data = fixture(tmp_path, monkeypatch)
    census, binding, build, model_dir, _units = data
    card_path = model_dir / "shipcard.json"
    shipcard.write_shipcard(card_path, shipcard.build_shipcard(model_dir, build=build, lane="tessera"))
    census_path = tmp_path / "census.json"
    census_path.write_text(_text(census))
    recipe_path = tmp_path / "layer_config.json"
    recipe_path.write_text(binding["layer_config_json"])
    args = ["fill-route-census", str(card_path), "--census", str(census_path), "--model-dir", str(model_dir)]
    if not missing_recipe:
        args += ["--layer-config", str(recipe_path)]
    assert main(args) == (2 if missing_recipe else 0)
    card = shipcard.load_shipcard(card_path)
    if missing_recipe:
        assert card["slots"]["route.census"] is None
    else:
        assert card["slots"]["route.census"]["census_evidence_sha256"]
        assert not [p for p in shipcard.verify(card, model_dir=model_dir) if p.startswith("route.census:")]
        card["build"]["layer_config_sha"] = "0" * 64
        assert any(p.startswith("route.census:") for p in shipcard.verify(card, model_dir=model_dir))


def test_duplicate_json_keys_do_not_replace_price_units():
    with pytest.raises(receipt.TesseraRouteReceiptError, match="duplicate"):
        receipt.parse_census_json('{"unit": "BF16", "unit": "BF16"}', where="fixture")


def test_unknown_raw_schema_and_legacy_table_are_not_v5_evidence(tmp_path, monkeypatch):
    from dataclasses import replace
    data = fixture(tmp_path, monkeypatch)
    data[0]["schema"] = "tessera.serving.route_census/unknown"
    with pytest.raises(receipt.TesseraRouteReceiptError, match="schema"):
        make(data)
    data[0]["schema"] = receipt.SCOPED_CENSUS_SCHEMA
    table, formats = receipt._current_scoped_contract()
    monkeypatch.setattr(receipt, "_current_scoped_contract", lambda: (replace(table, schema=lane.LANE_ELIGIBILITY_SCHEMA_TESSERA_V4), formats))
    with pytest.raises(receipt.TesseraRouteReceiptError, match="v5|legacy"):
        make(data)


def test_member_dimensions_cannot_attest_executed_shape_predicates(tmp_path, monkeypatch):
    from dataclasses import replace
    data = fixture(tmp_path, monkeypatch, structure="dense")
    table, formats = receipt._current_scoped_contract()
    cells = tuple(replace(cell, predicates=(("out_features", "equals", 128),)) for cell in table.cells)
    monkeypatch.setattr(receipt, "_current_scoped_contract", lambda: (replace(table, cells=cells), formats))
    with pytest.raises(receipt.TesseraRouteReceiptError, match="predicate|executed"):
        make(data)


@pytest.mark.parametrize("structure,combined", [("routed_moe", False), ("routed_moe", True), ("dense", False)])
def test_compiled_scope_needs_single_attributable_moe_launch(tmp_path, monkeypatch, structure, combined):
    from dataclasses import replace
    data = fixture(tmp_path, monkeypatch, structure=structure)
    raw, binding, build, _model_dir, _units = data
    recipe = json.loads(binding["layer_config_json"])
    scope = recipe["__prismaquant__"]["tessera_serving_scope"]
    scope["target"]["execution_mode"] = "compiled"
    for context in scope["by_unit"].values(): context["execution_mode"] = "compiled"
    build.update(_scope_fields(scope))
    binding["layer_config_json"] = _text(recipe)
    build["layer_config_sha"] = _sha(binding["layer_config_json"])
    raw["runtime"]["execution_mode"], raw["compiled"] = "compiled", True
    for rows in raw["records"].values():
        for row in rows.values():
            row["shape"] = "M*:N128:K128"
            if combined: row["symbol"] = "torch.bmm+vllm.fused_moe.modular_kernel:TRITON"
    table, formats = receipt._current_scoped_contract()
    cells = tuple(replace(cell, execution_modes=("eager", "compiled")) for cell in table.cells)
    monkeypatch.setattr(receipt, "_current_scoped_contract", lambda: (replace(table, cells=cells), formats))
    if structure == "dense" or combined:
        with pytest.raises(receipt.TesseraRouteReceiptError): make(data)
    else:
        record = make(data)
        assert record["passed"] is True
        assert not tessera_shipcard.verify_route_census_record(
            "route.census", record, card={"build": build}, model_dir=data[3])


@pytest.mark.parametrize("assigned_t2,served_t2", [(True, True), (True, False), (False, True)])
def test_census_binds_activation_while_wire_is_identical(tmp_path, monkeypatch, assigned_t2, served_t2):
    from dataclasses import replace
    from prismaquant.activation_operators import FP8_T2

    data = fixture(tmp_path, monkeypatch, structure="dense")
    census, binding, build, model, units = data
    weight = model / "model.safetensors"
    wire_sha = hashlib.sha256(weight.read_bytes()).hexdigest()
    if assigned_t2:
        assignment = json.loads(binding["layer_config_json"])
        for unit in units:
            assignment[unit]["activation_contract"] = FP8_T2
        binding["layer_config_json"] = _text(assignment)
        build["layer_config_sha"] = _sha(binding["layer_config_json"])
    if served_t2:
        config = json.loads(binding["config_json"])
        quant = config["quantization_config"]
        quant["quant_method"] = "tessera_activation_v1"
        quant["config_groups"]["group_0"]["scheme"]["activation_contract"] = FP8_T2
        manifest = json.loads(binding["manifest_json"])
        next(iter(manifest["modules"].values()))["activation_contract"] = FP8_T2
        for key, doc, path in (("config_json", config, "config.json"),
                               ("manifest_json", manifest, "tessera_serving_manifest.json")):
            binding[key] = _text(doc)
            (model / path).write_text(binding[key])
            census["checkpoint_sidecars"][path] = _sha(binding[key])
        for rows in census["records"].values():
            next(iter(rows.values()))["contract"] = FP8_T2
        table, formats = receipt._current_scoped_contract()
        scoped = replace(table, cells=tuple(replace(cell, activation_contract=FP8_T2) for cell in table.cells))
        monkeypatch.setattr(receipt, "_current_scoped_contract", lambda: (scoped, formats))
    assert hashlib.sha256(weight.read_bytes()).hexdigest() == wire_sha
    if assigned_t2 == served_t2:
        record = make(data)
        assert record["passed"]
        assert not tessera_shipcard.verify_route_census_record(
            "route.census", record, card={"build": build}, model_dir=model)
    else:
        with pytest.raises(receipt.TesseraRouteReceiptError, match="written activation_contract"):
            make(data)
