"""Check PACT package publication with pinned CPU fixtures."""

from base64 import b64decode
from dataclasses import asdict
from itertools import combinations, product
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.numpy import load_file, save_file
from safetensors.torch import save_file as save_torch_file
from tessera.fused_frame import frame_bytes, pack_fused
from tessera.metadata import fused_module
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from prismaquant import pact_campaign
from prismaquant.commingling_receipt import ComminglingScope
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex
from prismaquant.model_profiles import profile_from_config
from prismaquant.pact_campaign_io import campaign_json, read_pin, write
from prismaquant.pact_campaign_jobs import require_placement
from prismaquant.pact_campaign_plan import build_campaign_plan
from prismaquant.pact_campaign_report import catalog_frontier, file_ref, report_campaign
from prismaquant.pact_campaign_roles import block_format_key, censused_head_owner, format_lane
from prismaquant.pact_checkpoint_catalog import (
    CONFIG, INDEX, MANIFEST, MTP_HEAD_ERROR, REVISION_README, SCHEMA, SENSITIVITY, SERVING, UPLOAD_PLAN, WEIGHT_INDEX,
    CheckpointCatalog, encode_choices, gb_bytes, main, required_engine_args, tier_grid, verify_revision_trees,
)
from prismaquant.pact_platform_tiers import resolve_platform_tier
from prismaquant.pact_v2_binder import BlockOption, OperatorUse, TraceEdge
from tests.pact_v2_fixtures import BF, D, FP4, FP8, P, QWEN4_IMAGE, census_row, one_block, op_row, price, receipt_fixture


FORMATS = (FP4 + "_R896", FP8 + "_R1024", BF + "_R1024")
MENUS = {"blackwell": FORMATS, "fp8": FORMATS[1:], "a16": FORMATS[2:]}
BODY = "model.language_model.layers.0.mlp.experts"
HEAD = "language_model.lm_head"
EXPERTS = tuple(BODY + ".0." + role for role in ("gate_proj", "up_proj", "down_proj"))
FIXED = "model.language_model.embed_tokens.weight"
VISION = "model.visual.proj.weight"
MTP = "mtp.proj.weight"
PLE = "model.language_model.layers.0.ple.ngram_embedding.shard_0.weight"
# Solved optimum cases for each edition. A catalog uses max, mid and min; each case of the second row breaks one rule.
OPTIMUM = dict(
    blackwell=dict(max={}, mid=dict(resident=[19_000_000_000]), min=dict(resident=[18_000_000_000]),
                   sat=dict(resident=[19_500_000_000]), wire=dict(wire=10**9), placement=dict(placement=[99_000_000_000]),
                   latency=dict(latency_ms=1000), none=dict(resident=[1])),
    fp8=dict(max={}, min=dict(resident=[18_800_000_000])), a16=dict(max={}))


def _json(path):
    return campaign_json(path.read_bytes())


def _replace(root, path, doc):
    raw = codec.encoded(doc)
    (root / path).write_bytes(raw)
    return dict(path=path, sha256=bytes_sha256hex(raw), byte_count=len(raw))


def _prices(module, fmt):
    i = FORMATS.index(fmt)
    increments = (0, 500_000_000, 1_200_000_000) if module == BODY else (0, 300_000_000, 1_500_000_000)
    roles = [unit.rsplit(".", 1)[1] for unit in EXPERTS] if module == BODY else ["weight"]
    frame = 2 + i + (module == BODY) + sum(frame_bytes([role]) for role in roles)
    return frame, increments[i] + 500_000_000, (19, 8, 0)[i]


def _mixed_fixture_census(root, receipt, module, units, assignments, mixed):
    from tessera.expert_classes import build_expert_metadata
    from tessera.export_serving import grid_for, routed_stack_resident_bytes
    from tessera.serving_plan import family_for
    from tessera.serving.dispatch_spec import ROUTED_WINDOW_NVFP4_T2, routed_class_launch_pair
    from tessera.wire_recipes import served_recipe

    from prismaquant.tessera_formats import get_tessera_family
    from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin

    def coordinates(assignment):
        return tuple(format_lane(assignment[unit])[2] for unit in units)

    family, activation, _ = format_lane(next(iter(mixed[0].values())))
    formats = sorted({fmt for row in mixed for fmt in row.values()}, key=lambda fmt: format_lane(fmt)[2])
    rungs = [format_lane(fmt)[2] for fmt in formats]
    anchor = f"{formats[0]}/{module}"
    routed = module == BODY
    scope, runtime = receipt["scope"], load_tessera_serving_runtime_pin()
    scope.update(tessera_commit=runtime.commit, contract_sha256=runtime.contract_sha256)
    cases = {block_format_key(row): row for row in [*assignments, *(dict.fromkeys(units, fmt) for fmt in formats)]
             if all(format_lane(fmt)[:2] == (family, activation) for fmt in row.values())}
    if routed:
        grid = grid_for({BF: "BF16", FP8: "E4M3", FP4: "E2M1x2"}[family])
        bits, = {served_recipe(grid, q, "routed_moe").window_bits for q in rungs}
        table = write(root, "served-table", bytes((1 << bits) * (1 if family == FP4 else 2)))
        library = {BF: "value", FP8: "e4m3", FP4: None}[family]
        uniform = ROUTED_WINDOW_NVFP4_T2 if library is None else routed_class_launch_pair(library, uniform=True)
        classes = routed_class_launch_pair(library) if library is not None else uniform
        experts = len(units) // 3
        scope.update(required_fused_strata=["fixture"], routing_histogram={f"0/{e}": 1 for e in range(experts)})
        sample_rates = coordinates(mixed[0])
        pairs = list(zip(sample_rates[::3], sample_rates[2::3]))
        count = len(set(pairs))
        lane = uniform if count == 1 else classes
        controls = [dict(rung=q, delta_ticks=0, lane=lane) for q in rungs]
        receipt["fused_models"].extend(dict(
            kind="routed_class_additive_v1", predicate="executed_lane_and_routed_classes_v1", phase=p,
            operator=anchor, lane=lane, reference_q256=rungs[0], reference_ticks=receipt["ticks_per_ms"],
            routing_histogram=[1] * experts, class_count_bounds=[count, count], covered_w13_rungs=rungs,
            covered_w2_rungs=rungs, w13_deltas=controls, w2_deltas=controls,
            class_overhead_ticks=[dict(rung=count, delta_ticks=0, lane=lane)], evidence="trials",
            held_out=[dict(stratum="fixture", q=[q for pair in pairs for q in pair], lane=lane,
                           observed_interval_ticks=[receipt["ticks_per_ms"]] * 2, aa_band_ticks=0, aa_evidence="trials")],
        ) for p in scope["phases"])
    records, prices = [], {}
    for tag, assignment in cases.items():
        qs = coordinates(assignment)
        mixed_rates = len(set(qs)) > 1
        key = f"{tag}/{module}"
        op = op_row(family, module, units, qs) | dict(columns=256, role_rows=[256] * len(units),
                                                       activation_contract=activation)
        if routed:
            pairs = list(zip(qs[::3], qs[2::3]))
            config = build_expert_metadata(dict(w13=[[g, g] for g, _ in pairs], w2=[[d] for _, d in pairs]))
            layouts = []
            for i, (unit, q) in enumerate(zip(units, qs, strict=True)):
                receipt["evidence"][f"served_table.0.{module}.{family}.{activation}.{i}.{q}"] = table
                rates = get_tessera_family(family).column_schedule(q, 256, recipe=served_recipe(grid, q, "routed_moe"))
                layouts.append(dict(expert=i // 3, group="w2" if i % 3 == 2 else "w13", rows=256, cols=256,
                                    projection=unit.rsplit(".", 1)[-1], rates=list(rates), window_bits=bits,
                                    table_sha256=table["sha256"]))
            size = sum(routed_stack_resident_bytes(family_for(grid), len(pairs), layouts,
                       expert_classes=config["expert_classes"], native_library=library, activation_contract=activation))
            lane = uniform if len(set(pairs)) == 1 else classes
            op.update(structure="routed_moe", launches=dict.fromkeys(scope["phases"], lane))
            parts = {"stack": size}
        else:
            sizes = [(_prices(BODY, fmt)[1] if fmt in FORMATS else 800_000_000)
                     for fmt in (assignment[unit] for unit in units)]
            parts = {f"tessera_native.roles.{i}.words": size // len(units) + (i < size % len(units))
                     for i, size in enumerate(sizes)}
        records.extend(census_row(0, f"{key}/{name}", size, [(key, module, name)]) for name, size in parts.items())
        scope["operators"][key] = op
        source = ("routed_class_additive_v1" if routed else "measured_whole_tuple") if mixed_rates else "isolated"
        prices[tag] = (sum(parts.values()), anchor if mixed_rates and routed else key, source)
    return records, prices


def _reports(root, put, plan, topology, source, members, frames, wires, fixed_members, fixed_format, mixed, body, body_formats,
             *, emb_stock=None, optimum=False, shared_lut=False, alphabets=None):
    receipt = receipt_fixture(root)
    scope = receipt["scope"]
    scope.update(profile_sha256=plan["sha256"], structure="routed_moe",
                 routing_trace_sha256="b" * 64, routing_histogram={"0": 1}, tessera_e4m3_decode_once="0")
    fixed = gb_bytes("17")
    stock = "stock/fixed"
    base_mod = FIXED if emb_stock is None else "model.language_model.norm.weight"
    stock_mods = (base_mod,) if emb_stock is None else (base_mod, emb_stock[0])
    scope["operators"][stock] = op_row("stock", base_mod, stock_mods, (1024,) * len(stock_mods)) | {"modules": list(stock_mods)}
    records = [census_row(0, "fixed", fixed, [(stock, base_mod, "weight")])]
    fixed_frames, stock_owners, fixed_families = {}, [(stock, base_mod)], ()
    if emb_stock is not None:
        records.append(census_row(0, "embed", emb_stock[1], [(stock, emb_stock[0], "buffer.body")]))
        fixed += emb_stock[1]
        stock_owners.append((stock, emb_stock[0]))
    for module, units in fixed_members.items():
        wire, resident, _ = _prices(module, fixed_format)
        label = f"{fixed_format}/{module}"
        family, _, rung = fixed_format.rpartition("_R")
        scope["operators"][label] = op_row(family, module, units, (int(rung),) * len(units)) | {
            "structure": "routed_moe" if module == BODY else "dense"}
        records.append(census_row(0, module, resident, [(label, module, "weight")]))
        fixed += resident
        fixed_frames[module] = wire
        stock_owners.append((label, module))
        fixed_families = (family,)
    b2, options = {}, {}
    for module, units in members.items():
        options[module] = {}
        assignments = [dict.fromkeys(units, fmt) for fmt in (body_formats if module == body else FORMATS)]
        if module == body:
            assignments.extend(mixed)
        mixed_prices = {}
        if module == body and mixed:
            backing_rows, mixed_prices = _mixed_fixture_census(root, receipt, module, units, assignments, mixed)
            records.extend(backing_rows)
        for assignment in assignments:
            fmt = block_format_key(assignment)
            family = next(iter(assignment.values())).split("_R")[0]
            rungs = tuple(int(value.split("_R")[1].split("@")[0]) for value in assignment.values())
            key = f"{fmt}/{module}"
            wire = frames[key]["container_bytes"]
            components = ([0 if value == mixed[0][unit] else 2 for unit, value in assignment.items()]
                          if len(mixed) > 1 and module == body and fmt not in FORMATS else None)
            if module == BODY and fmt in mixed_prices:
                components = [4 * (i == 0) + 10 * (value != mixed[0][unit])
                              for i, (unit, value) in enumerate(assignment.items())]
            _, resident, loss = (_prices(BODY if module == body else module, fmt) if fmt in FORMATS
                                 else (wire, 900_000_000, sum(components) if components is not None else 4))
            if optimum == "tie" and module == HEAD and fmt in FORMATS[1:]:
                # Two formats tie at loss 0. The format with fewer wire bytes has more resident bytes.
                resident, loss = (2_000_000_000, 800_000_000)[FORMATS.index(fmt) - 1], 0
            use, time_source = key, "isolated"
            if fmt in mixed_prices:
                resident, use, time_source = mixed_prices[fmt]
            else:
                scope["operators"][key] = op_row(family, module, units, rungs) | {
                    "structure": "routed_moe" if module == BODY else "dense"}
                if operator := next(iter(assignment.values())).partition("@")[2]:
                    scope["operators"][key]["activation_contract"] = operator
                records.append(census_row(0, key, resident, [(key, module, "weight")]))
            if components is not None:
                loss = sum(components)
            options[module][fmt] = BlockOption(assignment, loss, wire, {D: 1, P: 1},
                                                (OperatorUse(use, module, units),), (resident,), (0,), (0,),
                                                time_source=time_source)
            for i, (unit, fmt) in enumerate(assignment.items()):
                cost = components[i] if components is not None else loss if i == 0 else 0
                b2.setdefault(unit, {}).setdefault(fmt, dict(b2=cost, wire_sha256="a" * 64))
    if mixed:
        from tests.pact_timing_fixtures import held_out_capture, pin_measured_tuples, pin_timing_capture, routed_control_capture

        ticks = receipt["ticks_per_ms"]
        models = receipt["fused_models"]
        if models:
            captures = []
            for model in models:
                # A k > 1 control names k distinct covered expert profiles; zero deltas give it zero projection.
                profiles = list(product(*([row["rung"] for row in model[f]] for f in ("w13_deltas", "w2_deltas"))))
                def expert_tuple(k):
                    pairs = profiles[:k] + profiles[:1] * (len(model["routing_histogram"]) - k)
                    return [dict(q=[q for pair in pairs for q in pair])] if k > 1 else []
                observations = [(group, row["rung"], ticks, *(expert_tuple(row["rung"]) if group == "class_count" else []))
                                for group, field in (("w13", "w13_deltas"), ("w2", "w2_deltas"),
                                                     ("class_count", "class_overhead_ticks"))
                                for row in model[field]]
                captures.append(routed_control_capture(model["operator"], model["phase"], model["lane"],
                                                       model["reference_q256"], ticks, observations))
            pin_timing_capture(root, receipt, "trials", dict(routed_controls=captures,
                               held_out=[held_out_capture(m) for m in models]))
        else:
            pin_measured_tuples(root, receipt, [(phase, [key], ticks) for phase in scope["phases"]
                                for key, op in scope["operators"].items() if len(set(op["reference_rungs"])) > 1])
    present = sorted({op["family"] for op in scope["operators"].values()} - {"stock"})
    for phase, size in product(scope["phases"], (1, 2)):
        for families in combinations(present, size):
            receipt["checkpoint_rows"].append(dict(phase=phase, active_set=sorted(families), price=price(0)))
    edges = ()
    if len(members) == 2:
        edges = (TraceEdge("body-to-head", 0, 1),)
        for phase in scope["phases"]:
            lanes = [{tuple(row["launches"][phase]) for row in scope["operators"].values() if module in row["modules"]}
                     for module in members]
            for left, right in product(*map(sorted, lanes)):
                receipt["boundary_rows"].append(dict(phase=phase, edge=edges[0].edge_id, left=left,
                                                     right=right, price=price(0)))
    if shared_lut:
        owners = []
        for module in (BODY, HEAD):
            key = f"{FORMATS[2]}/{module}"
            private = next(row for row in records if row["backing"] == key)
            private["byte_count"] -= 100_000_000
            owners.append((key, module, "lut"))
        records.append(census_row(0, "shared-lut", 100_000_000, owners))
    scope_digest = ComminglingScope.parse(scope).digest()
    receipt["inventory_basis"] = "resident_tensors"
    receipt["evidence"]["resident_tensors"] = put("census.json", dict(
        scope_sha256=scope_digest, modules={k: row["modules"] for k, row in scope["operators"].items()},
        backings=[{k: v for k, v in row.items() if k != "evidence"} for row in records]))
    if fixed_members:
        receipt["evidence"]["manifest/measured"] = put("measured-producer.json", _json(root / "arm-0" / MANIFEST))
    receipt["resident_inventory"] = [dict(row, evidence="resident_tensors") for row in records]
    lookup = None
    emb = _json(root / plan["path"]).get("embedding", {})
    if "formats" in emb:
        from prismaquant.commingling_receipt import ComminglingReceipt
        from prismaquant.pact_campaign_mixed import lookup_prices
        owner = emb["owner"]
        b2[owner] = {fmt: dict(shape=emb["shape"], b2=loss, wire_sha256=None if not loss else wires[fmt][owner]["blob_sha256"])
                     for fmt, loss in zip(emb["formats"], (3, 1, 0), strict=True)}
        parsed = ComminglingReceipt.parse(receipt, directory=root, expected_scope=scope)
        unified = _json(root / plan["path"]).get("unified_memory")
        lookup, slots, choices, prices = lookup_prices(emb, parsed, b2, wires, unified)
        frames.update(prices)
        fixed -= emb_stock[1]
        stock_owners.remove(*slots)
        members = members | {owner: (owner,)}
        options[owner] = {choice.assignment[owner]: choice for choice in choices}
    shared = dict(scope=put("scope.json", scope), receipt=put("receipt.json", receipt),
                  sensitivity=[put("b2.json", {"per_unit": b2})], plan_inputs=plan, topology=topology, image=QWEN4_IMAGE,
                  catalog=put("wires.json", dict(catalog=wires, source_files=source, plan_inputs=plan)))
    editions, baseline = {}, None
    case = dict(workload=dict(unit="step", denominator=1, phases=[[1, 1]], decode_only=True),
                caps=dict(wire=None, resident=None, placement=None, latency_ms=None), objective="workload_ms")
    for edition, menu in MENUS.items():
        dest = root / edition
        families = {fmt.split("_R")[0] for fmt in menu}
        schedules = tuple(tuple(option for option in row.values()
                                if all(fmt in ("BF16", "BF16_HOST") or fmt.startswith("TESSERA_MCW1")
                                       or fmt.split("_R")[0] in families
                                       for fmt in option.assignment.values()))
                          for row in options.values())
        schedule = asdict(one_block(root, receipt, schedules[0][0], blocks=schedules, fixed_resident=(fixed,), embedding=lookup,
                                    fixed_wire=sum(fixed_frames.values()), fixed_families=fixed_families,
                                    edges=dict.fromkeys(scope["phases"], edges)).schedule)
        schedule_ref = write(dest, "schedule.json", codec.encoded(schedule))
        allowed = {}
        if edition != "blackwell" and (not fixed_members or fixed_format in menu):
            realized = {fmt for rows in schedules for option in rows for fmt in option.assignment.values()}
            allowed["allowed_formats"] = sorted(realized | (set() if not fixed_members else {fixed_format}))
        quant_params = _json(root / plan["path"])["quantizable_params"]
        prices = write(dest, "prices.json", codec.encoded(dict(
            inputs=shared | allowed, input_directory=str(root), scope_digest=scope_digest, schedule=schedule_ref,
            members=members, quantizable_params=quant_params, fixed_frames=fixed_frames, frames=frames,
            stock=stock_owners, shared_bf16_bytes=4, uniform_endpoints={}, cell_launch_agreement={},
            decode_once="0", **allowed, **alphabets, **({} if lookup is None or unified is None else {"unified_memory": unified}),
            **({"embed_host_bytes_by_rank": lookup["host_resident_bytes_by_rank"]}
               if "host_resident_bytes_by_rank" in (lookup or {}) else {}))))
        cases = {"full": case}
        if optimum:
            cases = {name: case | {"caps": case["caps"] | caps} for name, caps in OPTIMUM[edition].items()}
        pact_campaign.solve_campaign(dict(scope=shared["scope"], receipt=shared["receipt"], schedule=schedule_ref, cases=cases,
                                          goal="optimum" if optimum else "frontier", limits={}), root, dest, schedule_base=dest)
        solved = "stage3_frontier_summary.json"
        report_campaign(dict(prices=prices, solved=dict(path=solved, sha256=file_sha256hex(dest / solved)),
                             track=edition, summary_schema="fixture"), dest, dest / "report")
        summary = dest / "report" / solved
        editions[edition] = dict(prices=prices | {"path": f"{edition}/prices.json"},
                                 summary=dict(path=str(summary.relative_to(root)), sha256=file_sha256hex(summary)),
                                 **({"cases": [n for n in cases if n in ("max", "mid", "min")]} if optimum else {"case": "full"}))
        if baseline is None:
            baseline = _json(dest / next(iter(cases)) / "frontier.json")["points"][0]
    return editions, baseline, scope_digest


def _expert_scheme(roles, rates, scheme, tensors, module):
    profiles = [rates[i:i + 3] for i in range(0, len(rates), 3)]
    ids = sorted(range(len(profiles)), key=profiles.__getitem__)
    classes = []
    for slot, expert in enumerate(ids):
        gate, up, down = profiles[expert]
        profile = dict(w13=[gate, up], w2=[down])
        if classes and classes[-1]["q256"] == profile:
            classes[-1]["end"] += 1
        else:
            classes.append(dict(start=slot, end=slot + 1, q256=profile))
    groups = {}
    for group in ("w13", "w2"):
        matrix = [row["q256"][group] for row in classes for _ in range(row["start"], row["end"])]
        group_roles = [r for r in roles[:3] if r["group"] == group]
        groups[group] = dict(q256=matrix[0][0] if len({q for row in matrix for q in row}) == 1 else matrix,
                             rows=sum(r["rows"] for r in group_roles), columns=256,
                             roles=[[r["role"], r["rows"]] for r in group_roles],
                             wire_stride=max(tensors[r["wire"]].size for r in roles if r["group"] == group))
    scheme.update(expert_ids=ids, expert_classes=classes, groups=groups, experts=len(ids),
                  source_layout="out_first_chunked")
    payloads = {}
    for role in roles:
        expert = int(role["tensor"].split(".")[-3])
        slot = ids.index(expert)
        wire = f"{module}.{slot}.{role['role']}.wire"
        payloads[wire] = tensors.pop(role["wire"])
        role.update(expert=expert, storage_expert=slot, wire=wire)
    tensors.update(payloads)


def _tiny_fixture_codec(monkeypatch):
    # The arithmetic fixtures use one to four bytes per role and a 16-byte embedding pattern.
    from tessera import shared_alphabet

    hydrate = shared_alphabet.hydrate_shared_alphabet

    def restore(blob, tables, size):
        if not tables and (len(blob) <= 5 or blob in [bytes(range(16)) * n for n in (1, 2, 3)]):
            return blob
        return hydrate(blob, tables, size)

    monkeypatch.setattr(shared_alphabet, "hydrate_shared_alphabet", restore)


def _make_campaign(root, monkeypatch, *, encoded=None, passthrough=False, tied=False, missing_scale=False, fixed_head=False,
                   fixed_body=False, pure_text=False, text_mtp=False, mtp_residency=False, fixed_format=FORMATS[2], mixed=None,
                   body=BODY, planned=None, fixed_text=None, body_formats=None, config_fields=None,
                   embed_format=None, embed_resident_delta=0, mtp_wire_format=None, embed_price_digest=None, optimum=False, shared_lut=False,
                   unified_memory=None, mcw1_carry=None):
    def put(name, value):
        return write(root, name, codec.encoded(value))

    from tessera.shared_alphabet import SIDECAR_NAME, checkpoint_sidecar
    from prismaquant.pact_checkpoint_files import alphabet_inventory

    if not encoded:
        _tiny_fixture_codec(monkeypatch)
    pool, refs = {}, {}
    # This fixture uses the Python solver. Exercise the same receipt and publication code.
    monkeypatch.setattr(pact_campaign, "require_spark_host", lambda: None)
    mixed = [mixed] if isinstance(mixed, dict) else mixed or []
    body_formats = body_formats if body_formats is not None else FORMATS
    planned = planned or {}
    head = next((unit for unit, tensor in planned.get("source_keys", {}).items()
                 if tensor == "lm_head.weight"), "lm_head" if pure_text else HEAD)
    members = {body: tuple(mixed[0]) if mixed else EXPERTS, head: (head,)}
    if passthrough or tied:
        del members[head]
    fixed_members = {module: members.pop(module) for module, enabled in ((head, fixed_head), (BODY, fixed_body))
                     if enabled}
    producers = planned.get("producer_modules", {module: module for module in members | fixed_members})
    source_keys = {unit: unit + ".weight" for units in (members | fixed_members).values() for unit in units
                   } | planned.get("source_keys", {})
    ple = root / "ngram-00001.safetensors"
    topology = put("topology.json", dict(blocks=[dict(module=m, members=units, candidate_formats=[
                                                (f, f) for f in sorted(set(body_formats if m == body else FORMATS) | {
                                                    fmt for row in mixed if m == body for fmt in row.values()})])
                                                for m, units in members.items()],
                                         fixed_wire_manifest=dict.fromkeys(fixed_members, fixed_format)))
    save_torch_file({PLE: torch.tensor([7, 8], dtype=torch.bfloat16)}, ple)
    architecture = "Qwen3ForCausalLM" if pure_text else "Qwen4MoeForConditionalGeneration"
    head_config = dict(tie_word_embeddings=tied) if pure_text else dict(
        vision_config=dict(model_type="clip_vision_model"),
        text_config=dict(tie_word_embeddings=tied, mtp_num_hidden_layers=1,
                         mtp_use_dedicated_embeddings=not (passthrough or tied or mtp_residency),
                         mtp=dict(num_hidden_layers=1, layer_types=["full_attention"])))
    if pure_text and text_mtp:
        head_config["num_nextn_predict_layers"] = 1
    source_config = dict(model_type="qwen3" if pure_text else "llava", architectures=[architecture],
                         language_model_only=False, **head_config)
    source_config.update(config_fields or {})
    profile = profile_from_config(source_config)
    runtime = {module: profile.to_vllm_internal_name(module) for module in members | fixed_members}
    if head in runtime:
        runtime[head] = censused_head_owner((architecture,), source_keys[head])
    runtime.update(planned.get("runtime_modules", {}))
    optional = ({MTP: 14} if text_mtp else {}) if pure_text else {VISION: 10, MTP: 14}
    emb_owner, emb_rt, emb_res = "model.language_model.embed_tokens", "language_model.model.embed_tokens", 0
    mtp_mod, mtp_tensor = "mtp.layers.0.self_attn.o_proj", "mtp.layers.0.self_attn.o_proj.weight"
    fixed_text = ({"model.language_model.norm.weight": np.ones(4, dtype=np.float16)} if embed_format else
                  {FIXED: np.arange(4, dtype=np.float16).reshape(2, 2)}) | (fixed_text or {})
    if passthrough:
        fixed_text["lm_head.weight"] = np.zeros((2, 2), dtype=np.float16)
    fixed_text.update({key: np.arange(size // 2, dtype=np.float16) for key, size in optional.items()})
    window = {k: planned[k] for k in ("window_source", "window_source_kurtosis_threshold") if k in planned}
    plan_extra = dict(window)
    dynamic = isinstance(embed_format, list)
    raw = {}
    if dynamic:
        from prismaquant.pact_campaign_plan import _plan_embedding
        shape = [2048, 256]
        raw[FIXED] = torch.arange(2048 * 256).reshape(shape).bfloat16()
        plan_extra["embedding"] = emb = _plan_embedding(dict(candidate_formats=dict(embedding=embed_format)), source_config,
                                                        {FIXED: dict(shape=shape, dtype="BF16")}, [], 1)
        emb_res, = _mcw1_module(embed_format[0], shape, mcw1_carry[embed_format[0]])[2]["resident_bytes_by_rank"] \
            if embed_format[0].startswith("TESSERA_MCW1") else emb["resident_bytes_by_rank"][embed_format[0]]
        if unified_memory is not None:
            plan_extra["unified_memory"] = unified_memory
    elif embed_format:
        from prismaquant.pact_campaign_plan import _embedding_resident_bytes
        emb_res = _embedding_resident_bytes("E2M1x2", 896, 512, 256, 1)[0]
        plan_extra["embedding"] = dict(tensor=FIXED, owner=emb_owner, runtime_module=emb_rt, format=embed_format,
                                       entry={"grid": "E2M1x2", "q256": 896}, shape=[512, 256], resident_bytes_by_rank=[emb_res])
    if mtp_wire_format:
        plan_extra["mtp_plan"] = dict(entries={mtp_tensor: {"grid": "E4M3", "q256": 1024}}, members={mtp_mod: [mtp_mod]},
            formats={mtp_mod: mtp_wire_format}, stacks={}, source_keys={mtp_mod: mtp_tensor}, expert_units={}, runtime_modules={mtp_mod: mtp_mod})
    source_dir = root / "source"
    source_ref = put("source/config.json", source_config)
    original = source_dir / "original.safetensors"
    save_torch_file({k: torch.from_numpy(v) for k, v in fixed_text.items()}
                    | raw | {PLE: torch.tensor([7, 8], dtype=torch.bfloat16)}, original)
    source = put("source.json", {original.name: file_sha256hex(original)})
    quant_params = sum(len(units) * 4 for units in members.values()) + sum(t.numel() for t in raw.values())
    first_fixed = sum(tensor.size for tensor in fixed_text.values())
    if dynamic:
        plan_extra["unquantizable_unique_params"] = first_fixed + 4 * sum(map(len, fixed_members.values())) + 2
    plan = put("plan.json", dict(topology_sha256=topology["sha256"],
                                 total_unique_params=quant_params + first_fixed
                                 + 4 * sum(map(len, fixed_members.values())) + 2,
                                 quantizable_params=quant_params, tensor_parallel=1, architectures=[architecture],
                                 model=str(source_dir), config_sha256=source_ref["sha256"], index_sha256=None,
                                 engine_options=dict(language_model_only=True),
                                 output_head_tensor=None if tied else "lm_head.weight" if passthrough else source_keys[head],
                                 shared_files=dict(files={ple.name: dict(source=str(ple), sha256=file_sha256hex(ple))},
                                                   weight_map={PLE: ple.name}), fixed_members=fixed_members, expert_units={},
                                 producer_modules=producers, source_keys=source_keys,
                                 runtime_modules=runtime, **plan_extra,
                                 fixed_source_bytes=optional | {PLE: 4} | {k: v.nbytes for k, v in fixed_text.items()}, stacks={}))
    wires = {fmt: {} for fmt in FORMATS}
    arms, frames = [], {}
    for i, arm_format in enumerate((*body_formats, *([FORMATS[2]] * len(mixed)))):
        dest = root / f"arm-{i}"
        dest.mkdir()
        modules, tensors, groups, tables = {}, {}, {}, {}

        def frame_blob(fmt, module, fallback):
            if not encoded:
                return fallback, fallback
            full, stored, key, table = encoded[fmt]
            pool[key] = tables[key] = table
            refs[f"{fmt}/{module}"] = [key]
            return full, stored
        for module, units in (members | fixed_members).items():
            native = ("lm_head" if pure_text else HEAD) if module == head else producers.get(module, runtime[module])
            fmt = fixed_format if module in fixed_members else arm_format if module == body else FORMATS[min(i, 2)]
            assignment = mixed[i - len(FORMATS)] if module == body and i >= len(FORMATS) else dict.fromkeys(units, fmt)
            is_routed = module == BODY
            roles = []
            dense_frame = []
            for j, unit in enumerate(units):
                fmt = assignment[unit]
                family, _, rate = fmt.partition("_R")
                format_index = (FP4, FP8, BF).index(family)
                q256 = int(rate.split("@")[0])
                label = unit.rsplit(".", 1)[1] if module == body else "weight"
                blob = bytes([format_index + 1]) * (1 + format_index * (j == 0) if is_routed else 2 + format_index)
                if f"{family}_R{q256}" not in FORMATS:
                    blob += bytes([q256 % 251])
                full, blob = frame_blob(fmt, module, blob)
                digest = bytes_sha256hex(full)
                wires.setdefault(fmt, {})[unit] = dict(blob_sha256=digest, source_wire_sha256=digest, blob_bytes=len(full))
                if encoded:
                    wires[fmt][unit].update(stored_blob_bytes=len(blob), stored_blob_sha256=bytes_sha256hex(blob),
                                            shared_alphabet_sha256=encoded[fmt][2])
                role = dict(tensor=source_keys[unit], rows=256, cols=256,
                            role=label, q256=q256, cached_blob_sha256=digest)
                wire = unit + ".wire" if is_routed else native + ".wire_bytes"
                if is_routed:
                    role.update(wire=wire, source_tensor=BODY + (".gate_up_proj" if j % 3 < 2 else ".down_proj"),
                                group="w13" if j % 3 < 2 else "w2", expert=j // 3)
                    tensors[wire] = np.frombuffer(pack_fused([(label, role["rows"], blob)]), dtype=np.uint8)
                else:
                    dense_frame.append((label, role["rows"], blob))
                if format_index == 0 and "@" not in fmt:
                    scale = (0.5, 0.75, 0.25)[j % 3] if is_routed else 0.5
                    scale_name = (unit + ".input_global_scale" if is_routed else native + ".trellis_input_global_scale")
                    if not (missing_scale and unit == EXPERTS[1]):
                        tensors[scale_name] = np.array([scale], dtype=np.float32)
                    if is_routed:
                        role["input_global_scale"] = scale
                if encoded:
                    role["blob_bytes"] = tensors[wire].size if is_routed else len(blob)
                roles.append(role)
            if dense_frame:
                tensors[wire] = np.frombuffer(pack_fused(dense_frame), dtype=np.uint8)
            frame = sum(tensors[r["wire"]].size for r in roles) if is_routed else tensors[wire].size
            route = ("TESSERA_NVFP4", "TESSERA_FP8", "TESSERA_BF16")[format_index]
            grid = ("E2M1x2", "E4M3", "BF16")[format_index]
            structure = "routed_moe" if is_routed else "dense"
            modules[native] = dict(family=route, structure=structure, roles=roles, wire_bytes=frame,
                                   container_bytes=frame, resident_bytes_resident_mode=frame)
            static = format_index == 0 and "@" not in fmt
            if static and not is_routed:
                modules[native]["input_global_scale"] = 0.5
            scheme = dict(family=route, structure=structure, grid=grid, body="WINDOW",
                          plane="LUT" if format_index == 0 else "CHANNEL")
            groups[native] = dict(format="TESSERA", targets=[native], scheme=scheme)
            if "@" in fmt:
                operator = fmt.split("@")[1]
                modules[native]["activation_contract"] = scheme["activation_contract"] = operator
            rates = [role["q256"] for role in roles]
            if is_routed:
                _expert_scheme(roles, rates, scheme, tensors, module)
                modules[native].update({key: scheme[key] for key in ("source_layout", "expert_ids", "expert_classes", "experts")})
            else:
                scheme.update(q256=rates[0] if len(set(rates)) == 1 else rates, wire_bytes=frame, columns=256,
                              rows=sum(role["rows"] for role in roles), roles=[[r["role"], r["rows"]] for r in roles])
                modules[native]["q256"] = scheme["q256"]
            scales = (dict(w13=0.5, w2=0.25) if is_routed else dict(dense=0.5)) if static else None
            frames[f"{block_format_key(assignment)}/{module}"] = dict(container_bytes=frame, projections={}, roles_sha256=codec.sha256(roles),
                                           operative_scales=scales)
        lookup_fmt = embed_format[i] if dynamic else embed_format
        if dynamic and lookup_fmt.startswith("TESSERA_MCW1"):  # a C11 export of the Stage 1 carries
            from prismaquant.pact_checkpoint_files import sidecar_frame_identity
            eframe, scheme, modules[emb_owner], eblob = _mcw1_module(lookup_fmt, shape, mcw1_carry[lookup_fmt])
            tensors[emb_owner + ".wire_bytes"] = np.frombuffer(eframe, dtype=np.uint8)
            groups[emb_owner] = dict(format="TESSERA", targets=[emb_owner], scheme=scheme)
            frames[f"{lookup_fmt}/{emb_owner}"] = frame = sidecar_frame_identity(
                modules[emb_owner] | dict(source_module=emb_owner), {emb_owner + ".wire_bytes": bytes_sha256hex(eframe)})
            digest = bytes_sha256hex(eblob)
            spec_fields = {k: v for k, v in modules[emb_owner].items()
                           if k in ("kind", "k_hot", "k_cold", "split_row", "target_bpw", "alpha")}
            wires.setdefault(lookup_fmt, {})[emb_owner] = dict(  # the C11 cached-unit recipe
                blob_sha256=digest, source_wire_sha256=digest, blob_bytes=len(eblob), stored_blob_bytes=len(eblob), frame=frame,
                identity=dict(unit=emb_owner, source=dict(shape=shape), recipe=dict(body="MCW1", **spec_fields)))
        elif lookup_fmt and lookup_fmt != "BF16":
            height, width = plan_extra["embedding"]["shape"]
            grid, rate = (("BF16", int(lookup_fmt.split("_R")[1])) if dynamic else ("E2M1x2", 896))
            family, plane = ("TESSERA_BF16", "CHANNEL") if dynamic else ("TESSERA_NVFP4", "LUT")
            size = emb["resident_bytes_by_rank"][lookup_fmt][0] if dynamic else emb_res
            eblob = bytes(range(16)) * (i + 1 if dynamic else 1)
            efull, eblob = frame_blob(lookup_fmt, emb_owner, eblob)
            eframe = pack_fused([("embed_tokens", height, eblob)])
            tensors[emb_owner + ".wire_bytes"] = np.frombuffer(eframe, dtype=np.uint8)
            schema = dict(structure="embedding_gather", family=family, grid=grid, q256=rate, rows=height, wire_bytes=len(eframe))
            modules[emb_owner] = dict(schema, cols=width, container_bytes=len(eframe), resident_bytes_resident_mode=size,
                resident_bytes_by_rank=[size], roles=[dict(tensor=FIXED, role="embed_tokens", rows=height, cols=width,
                                                          q256=rate, blob_bytes=len(eblob))])
            groups[emb_owner] = dict(format="TESSERA", targets=[emb_owner], scheme=dict(schema, body="WINDOW", plane=plane,
                columns=width, roles=[["embed_tokens", height]]))
            frame = dict(roles_sha256=codec.sha256(modules[emb_owner]["roles"]), operative_scales=None,
                         container_bytes=len(eframe), wire_digests={emb_owner + ".wire_bytes": embed_price_digest or bytes_sha256hex(eframe)})
            frames[f"{lookup_fmt}/{emb_owner}"] = frame
            if dynamic:
                digest = bytes_sha256hex(efull)
                wires.setdefault(lookup_fmt, {})[emb_owner] = dict(blob_sha256=digest, source_wire_sha256=digest,
                    blob_bytes=len(efull), stored_blob_bytes=len(eblob), frame=frame, identity=dict(unit=emb_owner, source=dict(shape=shape),
                                                                   recipe=emb["entries"][lookup_fmt]))
        if mtp_wire_format:
            mblob = b"\x02\x02\x02"
            mfull, mblob = frame_blob(mtp_wire_format, mtp_mod, mblob)
            mframe = pack_fused([("o_proj", 256, mblob)])
            tensors[mtp_mod + ".wire_bytes"] = np.frombuffer(mframe, dtype=np.uint8)
            modules[mtp_mod] = dict(structure="dense", family="TESSERA_FP8", grid="E4M3", q256=1024, wire_bytes=len(mframe),
                container_bytes=len(mframe), resident_bytes_resident_mode=len(mframe),
                roles=[dict(tensor=mtp_tensor, role="o_proj", rows=256, cols=256, q256=1024, cached_blob_sha256=bytes_sha256hex(mfull))])
            if encoded:
                modules[mtp_mod]["roles"][0]["blob_bytes"] = len(mblob)
            groups[mtp_mod] = dict(format="TESSERA", targets=[mtp_mod], scheme=dict(structure="dense", family="TESSERA_FP8", grid="E4M3",
                q256=1024, body="WINDOW", plane="CHANNEL", rows=256, columns=256, roles=[["o_proj", 256]], wire_bytes=len(mframe)))
            frames[f"{mtp_wire_format}/{mtp_mod}"] = dict(roles_sha256=codec.sha256(modules[mtp_mod]["roles"]),
                operative_scales=None, container_bytes=len(mframe), wire_digests={mtp_mod + ".wire_bytes": bytes_sha256hex(mframe)})
        tensors.update(fixed_text)
        ignored = []
        if lookup_fmt == "BF16":
            tensors = {key: torch.from_numpy(value.copy()) for key, value in tensors.items()} | raw
            save_torch_file(tensors, dest / "model.safetensors")
            ignored.append(emb_owner)
        else:
            save_file(tensors, dest / "model.safetensors")
        conf = put(f"arm-{i}/{CONFIG}", dict(**source_config,
                   quantization_config=dict(quant_method="tessera", format="mixed-precision", config_groups=groups, ignore=ignored)))
        gate = dict(contract="tessera/serving/runtime_contract.json", contract_version=81, construction_census={},
                    allow_unserveable=False, allow_unrouted=False, passthrough_unrouted=False,
                    unserveable_overrides=[], unrouted=[], research_selected_decoder_only=[],
                    geometry=dict(attested_modules=1, unattested_modules=[], row_sliced_modules=[]))
        sealed = {} if passthrough or tied else dict(
            export_identity=dict(options={"require_lane": [], "target_platform": "sm_100"}))
        data, record = checkpoint_sidecar(tables)
        totals = dict(per_rank={"tp_size": 1})
        if data:
            (dest / SIDECAR_NAME).write_bytes(data)
            totals.update(shared_alphabet_bytes=len(data), on_disk_bytes=len(data) + sum(m["container_bytes"] for m in modules.values()))
            sealed["shared_alphabets"] = record
        manifest = put(f"arm-{i}/{MANIFEST}", dict(
            modules=modules, source="/scratch/body-src", git="47c9d81b1d1fcc8b0e43cec2ae369a739f15e4ea",
            target_platform="sm_100", requires_lanes=[], serving_gate=gate,
            routed_moe=dict(reason="fixture routed stack", modules=[], packed_source_tensors=1, unpacked_source_tensors=0),
            vllm_fp4_predicate=dict(attested={"build": "fixture"}), totals=totals, **sealed, **window))
        binding = put(f"arm-{i}/binding.json", dict(plan_inputs_sha256=plan["sha256"], source_files_sha256=source["sha256"],
                      config_sha256=conf["sha256"], manifest_sha256=manifest["sha256"], body_index_sha256=None,
                      tensors=dict.fromkeys(tensors, "model.safetensors"), **({"shared_alphabets": record} if data else {}),
                      files={"model.safetensors": file_sha256hex(dest / "model.safetensors")}))
        arms.append(dict(checkpoint=dest.name, binding=binding))
    emb_stock = (emb_rt + ".gather", emb_res + embed_resident_delta) if embed_format else None
    editions, baseline, scope_digest = _reports(root, put, plan, topology, source, members, frames, wires, fixed_members,
                                                fixed_format, mixed, body, body_formats, emb_stock=emb_stock, optimum=optimum,
                                                shared_lut=shared_lut, alphabets=alphabet_inventory(pool, refs))
    resident = baseline["resident_by_rank"][0]
    binding = dict(basis="unique_cuda_resident_tensors", scope_digest=scope_digest,
                   plan_inputs_sha256=plan["sha256"], source_files_sha256=source["sha256"])
    body = census_row(0, "body", resident, [("stock", "body", "weight")])

    def measure(component, size):
        backings = [body] + ([census_row(0, component, size, [("stock", component, "weight")])] if size else [])
        return put(f"{component or 'baseline'}-census.json", dict(
            **binding, body_assignment_sha256=baseline["assignment_sha256"], component=component, rank=0,
            backings=backings, resident_cuda_bytes=resident + size))

    baseline_ref = measure(None, 0)
    costs = {key: put(f"{key}-residency.json", dict(
        schema=f"{SCHEMA}.optional_residency.v1", component=key, **binding,
        baseline_assignment_sha256=baseline["assignment_sha256"], baseline_census=baseline_ref,
        enabled_census=measure(key, size))) if size else None
             for key, size in (("vision", 0 if pure_text else 10),
                               ("mtp", (22 + ((len(mframe) if encoded else 128) if mtp_wire_format else 0)) if MTP in optional and (passthrough or tied or text_mtp or mtp_residency) else 0))}
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "test": 1}, unk_token="[UNK]"))
    assets = dict([
        ("tokenizer.json", write(root, "tokenizer.json", tokenizer.to_str().encode())),
        ("tokenizer_config.json", put("tokenizer_config.json", dict(tokenizer_class="TokenizersBackend"))),
        ("chat_template.jinja", write(root, "chat_template.jinja", b"{{ messages[0].content }}")),
        ("preprocessor_config.json", put("preprocessor_config.json", dict(image_processor_type="CLIPImageProcessorPil"))),
        ("processor_config.json", put("processor_config.json", dict(processor_class="LlavaProcessor"))),
    ])
    flagship = "blackwell-min" if pure_text else "blackwell-min-vl"
    return dict(variants=editions, exports=arms, flagship=flagship, assets=assets, optional_resident_bytes=costs)


def _mcw1_module(fmt, shape, carry, blob=None):
    """The frame, config scheme and manifest module of a Tessera C11 MCW1 export at TP 1, with a real v1.4 unit."""
    from prismaquant.pact_embedding import lookup_bytes, parse_mcw1_format
    from tests.pact_v2_fixtures import mcw1_unit

    spec, (rows, cols) = parse_mcw1_format(fmt), shape
    if blob is None:  # each carried row holds one 8-byte tile segment (256 columns)
        blob = mcw1_unit(rows, cols, spec.kind, spec.k_hot, spec.k_cold, spec.split_row, range(carry[0] // 8))
    frame = pack_fused([("embed_tokens", rows, blob)])
    body = dict(kind=spec.kind, k_hot=spec.k_hot, k_cold=spec.k_cold, split_row=spec.split_row)
    scheme = dict(structure="embedding_gather", tp_axis="column", family="TESSERA_MCW1", body="MCW1", **body, rows=rows,
                  columns=cols, roles=[["embed_tokens", rows]], wire_bytes=len(frame))
    module = dict(scheme, **spec.rate(), cols=cols, container_bytes=len(frame), wire_bytes=len(blob),
                  roles=[dict(tensor=FIXED, role="embed_tokens", rows=rows, cols=cols, blob_bytes=len(blob), **spec.rate())],
                  resident_bytes_resident_mode=lookup_bytes(fmt, shape, 1, carry_blob_bytes_by_rank=[sum(carry)])[0],
                  resident_bytes_by_rank=lookup_bytes(fmt, shape, 1, carry_blob_bytes_by_rank=carry),
                  **({"carry_blob_bytes_by_rank": carry} if spec.kind else {}))
    del module["columns"]
    return frame, scheme, module, blob


def _package(root, spec, name="hf"):
    spec_path = root / write(root, name + ".json", codec.encoded(spec))["path"]
    result = root / name
    pact_campaign.main(["package", str(spec_path), str(result)])
    return result


def _copy_linked(src, dst):
    first = {}

    def copy(source, target):
        stat = os.stat(source)
        if (stat.st_dev, stat.st_ino) in first:
            return os.link(first[stat.st_dev, stat.st_ino], target)
        first[stat.st_dev, stat.st_ino] = shutil.copy2(source, target)
    shutil.copytree(src, dst, symlinks=True, copy_function=copy)


@pytest.fixture(scope="module")
def _packaged_goldens(tmp_path_factory):
    return {}, tmp_path_factory.mktemp("packaged")


@pytest.fixture
def packaged(_packaged_goldens, monkeypatch):
    """Package each campaign once per process; restore a mode- and hardlink-identical copy at its pinned path."""
    goldens, base = _packaged_goldens

    def restore(**options):
        key = tuple(sorted(options.items()))
        work = goldens.get(key)
        if work is None:
            goldens[key] = work = base / f"w{len(goldens)}"
            work.mkdir()
            _package(work, _make_campaign(work, monkeypatch, **options))
            _copy_linked(work, work.with_suffix(".golden"))
        else:
            monkeypatch.setattr(pact_campaign, "require_spark_host", lambda: None)
            _tiny_fixture_codec(monkeypatch)
            shutil.rmtree(work)
            _copy_linked(work.with_suffix(".golden"), work)
        return work / "hf"
    return restore


def _open(root):
    return CheckpointCatalog((root / "catalog" / INDEX).read_bytes(), (root / "catalog" / SENSITIVITY).read_bytes())


def test_native_checkpoint_preserves_the_export_window_policy(tmp_path, monkeypatch):
    """One CPU and under 512 MiB for the small catalog fixture."""
    policy = dict(window_source="auto_student_t5", window_source_kurtosis_threshold=-2.5)
    root = _package(tmp_path, _make_campaign(tmp_path, monkeypatch, planned=policy))
    evidence = _json(root / "catalog" / SERVING)["manifest"]
    native = _json(root / "main" / MANIFEST)
    for key, value in policy.items():
        assert evidence[key] == native[key] == value
    verify_revision_trees(root)


def test_pinned_campaign_packages_native_revisions_and_frozen_checkpoint(tmp_path, monkeypatch, capsys):
    from PIL import Image
    from transformers import AutoProcessor

    spec = _make_campaign(tmp_path, monkeypatch)
    imports = {name for name in sys.modules if name == "tessera.serving" or name.startswith("tessera.serving.")}
    root = _package(tmp_path, spec)
    scheme_modules = {"tessera.serving", "tessera.serving.scheme", "tessera.serving.dispatch_spec",
                      "tessera.serving.contract", "tessera.serving.activation_attestation", "tessera.serving.ext"}
    assert "tessera.serving.scheme" in sys.modules
    assert {name for name in sys.modules if name == "tessera.serving" or name.startswith("tessera.serving.")} <= imports | scheme_modules
    catalog = root / "catalog"
    opened = _open(root)
    choice = opened.select(gb_bytes("19"), "blackwell")
    assert choice.formats == (FORMATS[1], FORMATS[1])
    assert choice.resident_bytes == gb_bytes("18.8")
    assert choice.required_engine_args == ("--language-model-only",)
    assert "lm-head-tessera_e4m3_k1_r1024.safetensors" in choice.shards
    upload = verify_revision_trees(root)
    assert upload == _json(root / UPLOAD_PLAN)["revisions"]
    assert {INDEX, SENSITIVITY, REVISION_README} <= upload["main"].keys()
    loader = AutoProcessor.from_pretrained(root / "main", local_files_only=True, trust_remote_code=False)
    image = loader.image_processor(images=Image.new("RGB", (4, 4)))["pixel_values"][0]
    assert image.shape == (3, 224, 224)
    assert SERVING in upload["catalog"] and SERVING not in upload["main"]
    assert opened.index["tiers"]["blackwell-min-vl"]["required_engine_args"] == []
    assert opened.index["tiers"]["blackwell-min-vl"]["native_revision"] == "blackwell-min-vl"
    text_only = opened.index["tiers"]["blackwell-min"]
    assert text_only["required_engine_args"] == ["--language-model-only"] and text_only["native_revision"] is None
    assert "blackwell-min" not in upload and "vision-00001.safetensors" in upload["catalog"]
    for name in (CONFIG, WEIGHT_INDEX, MANIFEST):
        assert (root / "main" / name).samefile(root / "blackwell-min-vl" / name)
    fmt = opened.table["formats"].index(FORMATS[0])
    _, shard, wire, resident, loss = next(row for row in opened.table["blocks"][BODY] if row[0] == fmt)
    assert (sorted(opened.shards)[shard], wire, resident, loss) == ("block-001-01.safetensors", 100, 500_000_000, 19)
    assert "--language-model-only" in (root / "main" / REVISION_README).read_text()
    assert set(opened.tier_diff("blackwell-min", "main")["added"]) == {"vision-00001.safetensors"}
    assert "mtp-00001.safetensors" in upload["catalog"]
    assert not any(name.endswith("-mtp") for name in upload)
    with pytest.raises(ValueError, match="passthrough lm_head"):
        opened.select(gb_bytes("23"), "blackwell", mtp=True)
    recipe = _json(catalog / SERVING)
    forged = choice._replace(mtp=True, shards=(*choice.shards, "mtp-00001.safetensors"))
    with pytest.raises(ValueError, match="passthrough lm_head"):
        opened.write_checkpoint(forged, recipe, tmp_path)

    for name in ("ngram-00001.safetensors", "tokenizer.json"):
        original = (tmp_path / name).read_bytes()
        (tmp_path / name).write_bytes(b"mutated after packaging")
        assert (catalog / name).read_bytes() == (root / "main" / name).read_bytes() == original
    dest = tmp_path / "selected"
    fetched = []

    def fetch(name):
        fetched.append(name)
        return catalog / name

    with pytest.raises(ValueError, match="acknowledge required engine arguments"):
        opened.materialize(choice, fetch, dest)
    assert not fetched
    opened.materialize(choice, fetch, dest, acknowledge_engine_args=True)
    assert set(fetched) == {SERVING, *spec["assets"], *choice.shards}
    config = _json(dest / CONFIG)
    assert config["architectures"] == ["Qwen4MoeForConditionalGeneration"] and config["vision_config"]
    assert "language_model_only" not in config
    assert config["text_config"]["mtp"]["num_hidden_layers"] == 0
    weights = _json(dest / WEIGHT_INDEX)
    assert VISION not in weights["weight_map"] and MTP not in weights["weight_map"]
    assert set(weights["weight_map"].values()) == set(choice.shards)
    disk = sum((dest / filename).stat().st_size for filename in set(weights["weight_map"].values()))
    assert weights["metadata"]["total_size"] == 146
    manifest = _json(dest / MANIFEST)
    original = _json(tmp_path / "arm-1" / MANIFEST)
    assert manifest["required_engine_args"] == ["--language-model-only"]
    assert manifest["serving_gate"] == original["serving_gate"]
    assert manifest["source"] == original["source"] and manifest["git"] == original["git"]
    assert manifest["requires_lanes"] == original["requires_lanes"]
    assert manifest["routed_moe"] == dict(disposition="quantized", reason="fixture routed stack", modules=[],
                                          packed_source_tensors=1, unpacked_source_tensors=0, quantized_stacks=[BODY],
                                          quantized_source_tensors=2, quantized_logical_units=3)
    assert manifest["vllm_fp4_predicate"]["format"] == config["quantization_config"]["format"]
    assert manifest["vllm_fp4_predicate"]["quant_method"] == config["quantization_config"]["quant_method"]
    assert manifest["vllm_fp4_predicate"]["vllm_is_nvfp4_quantized"] is False
    assert manifest["totals"]["checkpoint_bytes"] == disk
    assert manifest["totals"]["per_rank"]["ranks"][0]["items"]["routed_moe_resident_mode_bytes"] == 101
    with safe_open(dest / weights["weight_map"][FIXED], framework="np") as handle:
        np.testing.assert_array_equal(handle.get_tensor(FIXED), [[0, 1], [2, 3]])
    info = opened.describe(choice)
    assert (info["payload_bpp"], info["whole_model_disk_bpp"], info["whole_model_resident_bpp"]) == (
        8 * 134 / 16, 8 * disk / 34, 8 * gb_bytes("18.8") / 20)
    for edition, menu in MENUS.items():
        for budget in range(gb_bytes("18"), gb_bytes("21"), gb_bytes("0.1")):
            feasible = []
            for left, right in product(menu, repeat=2):
                _, body_resident, body_loss = _prices(BODY, left)
                _, head_resident, head_loss = _prices(HEAD, right)
                resident = gb_bytes("17") + body_resident + head_resident
                if resident <= budget:
                    feasible.append((body_loss + head_loss, resident))
            if feasible:
                picked = opened.select(budget, edition)
                assert (picked.loss_ticks, picked.resident_bytes) == min(feasible)
            else:
                with pytest.raises(ValueError, match="requires at least"):
                    opened.select(budget, edition)

    main([str(root), "verify"])
    assert "Verified" in capsys.readouterr().out
    main([str(root), "select", "--vram-budget", "19", "--edition", "blackwell", "--no-vision"])
    selected = campaign_json(capsys.readouterr().out)
    assert selected["resident_bytes"] == gb_bytes("18.8")
    assert selected["required_engine_args"] == ["--language-model-only"]
    stale = root / "main/stale.json"
    stale.touch()
    with pytest.raises(ValueError, match="file roster"):
        verify_revision_trees(root)
    stale.unlink()
    cfg = root / "main" / CONFIG
    original = cfg.read_bytes()
    cfg.unlink()
    cfg.write_bytes(original.replace(b"Qwen4Moe", b"Qwen4Foo"))
    with pytest.raises(ValueError, match="file identity"):
        verify_revision_trees(root)
    cfg.unlink()
    cfg.symlink_to(dest / CONFIG)
    with pytest.raises(ValueError, match="symlink"):
        verify_revision_trees(root)

    damaged = catalog / choice.shards[0]
    damaged.unlink()
    damaged.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="identity"):
        opened.materialize(choice, catalog.joinpath, tmp_path / "corrupt", acknowledge_engine_args=True)
    assert not (tmp_path / "corrupt").exists()
    assert (dest / choice.shards[0]).stat().st_size > 7


@pytest.mark.parametrize("tied", [False, True])
def test_mtp_accepts_passthrough_or_tied_head(tmp_path, monkeypatch, tied):
    root = _package(tmp_path, _make_campaign(tmp_path, monkeypatch, passthrough=not tied, tied=tied))
    catalog = _open(root)
    for vision, mtp in product((False, True), repeat=2):
        choice = catalog.select(gb_bytes("21"), "blackwell", vision=vision, mtp=mtp)
        desc = catalog.describe(choice)
        assert desc["resident_params"] == (16 if tied else 20) + (5 if vision else 0) + (7 if mtp else 0)
        assert choice.resident_bytes == gb_bytes("18.7") + 10 * vision + 22 * mtp
        name = "blackwell-max" + "-vl" * vision + "-mtp" * mtp
        dest = tmp_path / name
        assert (root / name).exists() == (vision and not mtp)
        catalog.materialize(choice, (root / "catalog").joinpath, dest, acknowledge_engine_args=True)
        args = ([] if vision else ["--language-model-only"]) + (
            ["--speculative-config", '{"method":"mtp","num_speculative_tokens":1}'] if mtp else [])
        assert desc["required_engine_args"] == _json(dest / MANIFEST)["required_engine_args"] == args
        maps = _json(dest / WEIGHT_INDEX)["weight_map"]
        assert (MTP in maps) == mtp and (VISION in maps) == vision
        assert ("lm_head.weight" in maps) is not tied
        assert _json(dest / CONFIG)["text_config"]["mtp"]["num_hidden_layers"] == int(mtp)
    assert required_engine_args(dict(architectures=["Qwen3ForCausalLM"]), False) == ()


NEW_MTP = np.arange(7, 0, -1, dtype=np.float16)


def _mtp_source(root, spec, damage=None):
    """Stage an updated MTP source and bind the MTP residency census to it unless the census is stale."""
    from safetensors.torch import load_file as load_torch_file

    source = root / "mtp-update"
    source.mkdir()
    config = (root / "source" / CONFIG).read_bytes()
    (source / CONFIG).write_bytes(config + b" " * (damage == "config"))
    if damage == "extra-index":
        (source / WEIGHT_INDEX).write_bytes(b"{}")
    tensors = load_torch_file(root / "source" / "original.safetensors")
    tensors[MTP] = torch.from_numpy({"dtype": NEW_MTP.astype(np.float32)[:3], "shape": NEW_MTP[:6].reshape(2, 3)
                                     }.get(damage, NEW_MTP).copy())
    if damage == "body":
        tensors[FIXED] = tensors[FIXED] + 1
    save_torch_file(tensors, source / "original.safetensors")
    digest = file_sha256hex(source / "original.safetensors")
    if damage == "symlink-shard":
        (source / "original.safetensors").rename(root / "moved.safetensors")
        (source / "original.safetensors").symlink_to(root / "moved.safetensors")
    directory = {"dotdot": "mtp-update/../mtp-update", "symlink-dir": "linked"}.get(damage, source.name)
    if damage == "symlink-dir":
        (root / "linked").symlink_to(source)
    files = {"other.safetensors" if damage == "file" else "original.safetensors": "0" * 64 if damage == "pin" else digest}
    override = dict(directory=directory, revision={"revision": "", "space-revision": "  "}.get(damage, "e45bb952"),
                    files=list(files) if damage == "files-list" else files)
    spec["mtp_source"] = override
    stamp = dict(revision="e45bb952", files={"original.safetensors": digest})
    if damage != "stale-census":
        receipt = _json(root / spec["optional_resident_bytes"]["mtp"]["path"])
        census = _json(root / receipt["enabled_census"]["path"])
        receipt["mtp_source_sha256"] = codec.sha256(stamp)
        if damage != "stale-enabled-census":
            census["mtp_source_sha256"] = receipt["mtp_source_sha256"]
            receipt["enabled_census"] = _replace(root, "mtp-census-updated.json", census)
        spec["optional_resident_bytes"]["mtp"] = _replace(root, "mtp-residency-updated.json", receipt)
    if damage == "stamped-without-source":
        del spec["mtp_source"]
    return stamp


def test_package_takes_mtp_from_pinned_source(tmp_path, monkeypatch):
    spec = _make_campaign(tmp_path, monkeypatch, passthrough=True)
    stamp = _mtp_source(tmp_path, spec)
    root = _package(tmp_path, spec)
    shard = root / "catalog" / "mtp-00001.safetensors"
    np.testing.assert_array_equal(load_file(shard)[MTP], NEW_MTP)
    catalog = _open(root)
    assert catalog.shards["mtp-00001.safetensors"]["sha256"] == file_sha256hex(shard)
    assert not list((root / "catalog").glob(".mtp-*"))
    serving = _json(root / "catalog" / SERVING)
    assert serving["fixed_source"]["mtp_source"] == stamp
    assert serving["fixed_source"]["tensors"][MTP][2] == bytes_sha256hex(NEW_MTP.tobytes())
    verify_revision_trees(root, spec=tmp_path / "hf.json")
    dest = tmp_path / "mtp-tier"
    catalog.materialize(catalog.select(gb_bytes("21"), "blackwell", mtp=True), (root / "catalog").joinpath, dest,
                        acknowledge_engine_args=True)
    np.testing.assert_array_equal(load_file(dest / "mtp-00001.safetensors")[MTP], NEW_MTP)


@pytest.mark.parametrize("damage, error", [
    ("body", f"MTP source changes non-MTP tensors ['{FIXED}']"), ("config", "config or index differs"),
    ("extra-index", "config or index differs"),
    ("dtype", "MTP source tensor layout differs"), ("shape", "MTP source tensor layout differs"),
    ("pin", "file identity differs for original.safetensors"), ("file", "must be plan source shards"),
    ("revision", "invalid MTP source"), ("space-revision", "invalid MTP source"), ("files-list", "invalid MTP source"),
    ("dotdot", "invalid MTP source"), ("symlink-dir", "Not a directory: 'linked'"),
    ("symlink-shard", "Too many levels of symbolic links"), ("stale-census", "mtp resident receipt scope differs"),
    ("stamped-without-source", "mtp resident receipt scope differs"),
    ("stale-enabled-census", "optional census scope or body assignment differs"),
])
def test_package_refuses_unsafe_mtp_source(tmp_path, monkeypatch, capsys, damage, error):
    spec = _make_campaign(tmp_path, monkeypatch, passthrough=True)
    _mtp_source(tmp_path, spec, damage)
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec)
    assert error in capsys.readouterr().err
    assert not (tmp_path / "hf").exists()


@pytest.mark.parametrize("sealed", [True, False, None])
def test_merged_export_binds_part_digests_or_internal_sizes(sealed):
    """Tessera v90 size-mode exports record output_sizes; sealed and older exports record output_sha256."""
    from prismaquant.pact_campaign_plan import require_merged_partition

    field, values = ("output_sizes", (7, 9)) if sealed is False else ("output_sha256", ("a" * 64, "b" * 64))
    options = {} if sealed is None else dict(verify_digests=sealed)
    parts = [dict(index=i, path=f"part-{i}", **{field: {"model.safetensors": v}}) for i, v in enumerate(values)]
    manifest = dict(export_identity=dict(options=options), merged_from=parts)
    files = {f"part-{i:05d}-model.safetensors": v for i, v in enumerate(values)}
    require_merged_partition(manifest, files)
    require_merged_partition(manifest)
    if sealed is False:  # A release refuses parts that only a size binds, as Tessera serving_parts does.
        with pytest.raises(ValueError, match="digest-sealed"):
            require_merged_partition(manifest, files, require_digests=True)
    else:
        require_merged_partition(manifest, files, require_digests=True)
    other = "output_sha256" if sealed is False else "output_sizes"
    first = next(iter(files))
    # A wrong value or roster, the binding kind that the seal does not name, a bool, or mixed kinds.
    wrong = [dict(files, **{first: values[1]}), {first: values[0]},
             dict.fromkeys(files, "c" * 64) if sealed is False else dict.fromkeys(files, 7),
             dict(files, **{first: True}), dict(files, **{first: "7" if sealed is False else 7})]
    for bad in wrong:
        with pytest.raises(ValueError, match="differ from the export binding"):
            require_merged_partition(manifest, bad)
    for rows, opts in (([{"index": 0, "path": "p", other: {"model.safetensors": values[0]}}], options),
                       (parts, dict(verify_digests=1)), (parts, dict(verify_digests=not sealed if sealed is not None else False)),
                       ([dict(parts[0], **{field: {"model.safetensors": True if sealed is False else "0"}})], options)):
        with pytest.raises(ValueError, match="invalid merged_from"):
            require_merged_partition(dict(export_identity=dict(options=opts), merged_from=rows))
    if sealed is False:
        for size in (0, -1):
            with pytest.raises(ValueError, match="invalid merged_from"):
                require_merged_partition(dict(manifest, merged_from=[dict(parts[0], output_sizes={"model.safetensors": size})]))


@pytest.mark.parametrize("damage", [None, "one-shard", "two-shards", "index", "quantized-body", "fifo", "config-prefix"])
def test_indexed_mtp_source_needs_every_mtp_shard(tmp_path, damage):
    from prismaquant.pact_campaign_offload import mtp_source_identities, passthrough_identity

    shards = {"a.safetensors": ("mtp.a.weight", "body.a.weight"), "b.safetensors": ("mtp.b.weight", "body.b.weight"),
              "c.safetensors": ("mtp.c.weight",)}
    # The default prefixes call model.mtp.* an MTP tensor. The DeepSeek-V4.1 capabilities name only mtp.*.
    config = codec.encoded(dict(architectures=["DeepseekV41ForCausalLM"], model_type="deepseek_v41")) if (
        damage == "config-prefix") else b'{"architectures": []}'
    if damage == "config-prefix":
        shards["c.safetensors"] += ("model.mtp.d.weight",)
    mapping = {key: name for name, keys in shards.items() for key in keys}
    model, source = tmp_path / "model", tmp_path / "update"
    for root, step in ((model, 1), (source, -1)):
        root.mkdir()
        (root / CONFIG).write_bytes(config)
        (root / WEIGHT_INDEX).write_bytes(codec.encoded(dict(weight_map=mapping)) + b" " * (root == source and damage == "index"))
        for name, keys in shards.items():
            save_file({key: np.arange(4, dtype=np.float16)[::step if key.startswith(("mtp.", "model.mtp.")) else 1].copy()
                       + (root == source and damage == "quantized-body" and key == "body.b.weight") for key in keys},
                      root / name)
    if damage == "fifo":
        (source / "c.safetensors").unlink()
        os.mkfifo(source / "c.safetensors")
    plan = dict(model=str(model), config_sha256=file_sha256hex(model / CONFIG), index_sha256=file_sha256hex(model / WEIGHT_INDEX))
    files = {name: "0" * 64 if damage == "fifo" and name == "c.safetensors" else file_sha256hex(source / name)
             for name in list(shards)[:{"one-shard": 1, "two-shards": 2}.get(damage, 3)]}
    identities = passthrough_identity(model, mapping, ("mtp.a.weight", "mtp.b.weight", "mtp.c.weight", "body.a.weight"))
    override = dict(directory=source.name, revision="e45bb952", files=files)
    args = (plan, tmp_path, override, dict.fromkeys(shards, "pinned"), identities)
    if damage is None:
        stamp, result = mtp_source_identities(*args)
        assert stamp == dict(revision="e45bb952", files=files)
        assert result["body.a.weight"] == identities["body.a.weight"]
        assert all(result[key] == passthrough_identity(source, mapping, (key,))[key] != identities[key]
                   for key in ("mtp.a.weight", "mtp.b.weight", "mtp.c.weight"))
        return
    error = {"index": "config or index differs", "quantized-body": "changes non-MTP tensors ['body.b.weight']",
             "config-prefix": "changes non-MTP tensors ['model.mtp.d.weight']",
             "fifo": "staged input must be a regular file"}.get(damage, "hold every passthrough MTP tensor")
    with pytest.raises(ValueError, match=re.escape(error)):
        mtp_source_identities(*args)


@pytest.mark.parametrize("case,limit", [
    ("sparse", 2), ("head", 256), ("padded", None), ("passthrough", 2), ("placeholder", None),
])
def test_package_binds_actual_text_ids_to_usable_rows(tmp_path, monkeypatch, capsys, case, limit):
    fixed = {FIXED: np.zeros((512, 2), dtype=np.float16)} if case in ("head", "padded", "passthrough") else {}
    fields = {"image_token_id": 2} if case == "placeholder" else {}
    spec = _make_campaign(tmp_path, monkeypatch, fixed_text=fixed, config_fields=fields, passthrough=case == "passthrough")
    name = "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tmp_path / name))
    if case in ("sparse", "head"):
        tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "late": 256 if case == "head" else 7}, unk_token="[UNK]"))
    elif case == "placeholder":
        tokenizer.add_special_tokens(["<image>"])
    else:
        tokenizer.add_tokens(["late"])
    spec["assets"][name] = _replace(tmp_path, name, campaign_json(tokenizer.to_str()))
    if limit is None:
        assert (_package(tmp_path, spec) / "main" / name).is_file()
    else:
        with pytest.raises(SystemExit, match="2"):
            _package(tmp_path, spec)
        assert f"exceeds {limit} usable vocabulary rows" in capsys.readouterr().err
        assert not (tmp_path / "hf").exists()


@pytest.mark.parametrize("case, error", [
    ("zero-flag", "zero engine arguments"), ("mtp", MTP_HEAD_ERROR.split(".")[0]),
    ("mtp-flagship", "zero engine arguments"), ("fp8-as-blackwell", "Blackwell format menu differs"),
    ("empty-assets", "required loader assets"), ("no-scale", "input_global_scale"),
    ("invalid-tokenizer", "invalid tokenizer.json"), ("invalid-tokenizer-config", "invalid tokenizer_class"),
    ("broken-tokenizer", "tokenizer failed to encode"),
    ("text-processor", "image_processor"),
    ("bad-template", "chat template"), ("unknown-processor", "processor_class"),
    ("remote-code", "remote code"),
    ("missing-processor", "missing required loader asset preprocessor_config.json"),
    ("scope", "resident receipt scope differs"), ("under-floor", "below its passthrough payload"),
    ("wrong-assignment", "census scope or body assignment differs"), ("forged-total", "total differs from unique backings"),
    ("shrunk-body", "vision changed the body backings"), ("foreign-backing", "vision changed the body backings"),
    ("changed-arm", "file identity"),
    ("source-config", "export changed the source configuration"),
    ("ignored-target", "both declared and ignored"),
    ("unfinished-part", "unfinished export_partition"),
    ("export-image", "export-arm used a different serving image"),
    ("size-merged-export", "a release requires a digest-sealed merged export"),
    ("census-without-digest", "names no SHA-256 digest"),
])
def test_package_refuses_bad_inputs(tmp_path, monkeypatch, capsys, case, error):
    spec = _make_campaign(tmp_path, monkeypatch, missing_scale=case == "no-scale", passthrough=case == "mtp-flagship")
    if case == "zero-flag":
        spec["flagship"] = "blackwell-min"
    elif case in ("mtp", "mtp-flagship"):
        spec["flagship"] = "blackwell-min-vl-mtp"
    elif case == "fp8-as-blackwell":
        spec["variants"]["blackwell"] = spec["variants"]["fp8"]
    elif case == "empty-assets":
        spec["assets"] = {}
    elif case in ("invalid-tokenizer", "invalid-tokenizer-config"):
        name = "tokenizer_config.json" if case.endswith("config") else "tokenizer.json"
        spec["assets"][name] = _replace(tmp_path, name, {})
    elif case == "broken-tokenizer":
        name = "tokenizer.json"
        doc = _json(tmp_path / name)
        doc["model"]["unk_token"] = "absent-from-vocabulary"
        spec["assets"][name] = _replace(tmp_path, name, doc)
    elif case == "bad-template":
        name = "chat_template.jinja"
        (tmp_path / name).unlink()
        spec["assets"][name] = write(tmp_path, name, b"{% if ")
    elif case in ("unknown-processor", "text-processor"):
        name = "processor_config.json"
        processor = "MissingProcessor" if case == "unknown-processor" else "TokenizersBackend"
        spec["assets"][name] = _replace(tmp_path, name, dict(processor_class=processor))
    elif case == "remote-code":
        name = "processor_config.json"
        spec["assets"][name] = _replace(tmp_path, name, dict(processor_class="LlavaProcessor",
                                       auto_map={"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"}))
    elif case == "missing-processor":
        del spec["assets"]["preprocessor_config.json"]
    elif case in ("scope", "under-floor", "wrong-assignment", "forged-total", "shrunk-body", "foreign-backing",
                  "census-without-digest"):
        ref = spec["optional_resident_bytes"]["vision"]
        receipt = _json(tmp_path / ref["path"])
        if case == "scope":
            receipt["scope_digest"] = "b" * 64
        elif case == "census-without-digest":  # release residency stays digest-bound
            census_ref = receipt["enabled_census"]
            receipt["enabled_census"] = dict(path=census_ref["path"], size=(tmp_path / census_ref["path"]).stat().st_size)
        else:
            census_ref = receipt["enabled_census"]
            census = _json(tmp_path / census_ref["path"])
            if case == "wrong-assignment":
                census["body_assignment_sha256"] = "a" * 64
            elif case == "forged-total":
                census["resident_cuda_bytes"] += 1
            elif case == "shrunk-body":
                census["backings"][0]["byte_count"] -= 1_000_000
                census["backings"][1]["byte_count"] += 1_000_000
            elif case == "foreign-backing":
                census["backings"][1]["owners"][0]["module"] = "body.extra"
            else:
                census["resident_cuda_bytes"] -= 9
                census["backings"][-1]["byte_count"] = 1
            receipt["enabled_census"] = _replace(tmp_path, census_ref["path"], census)
        spec["optional_resident_bytes"]["vision"] = _replace(tmp_path, ref["path"], receipt)
    elif case == "changed-arm":
        arm = tmp_path / "arm-0/model.safetensors"
        arm.write_bytes(arm.read_bytes()[:-1] + b"x")
    elif case in {"source-config", "ignored-target", "unfinished-part", "size-merged-export"}:
        for arm in spec["exports"]:
            root = tmp_path / arm["checkpoint"]
            ref = arm["binding"]["path"]
            binding = _json(tmp_path / ref)
            if case in ("unfinished-part", "size-merged-export"):
                manifest = _json(root / MANIFEST)
                if case == "unfinished-part":
                    manifest["export_partition"] = dict(index=0, count=2)
                else:  # Tessera v90 merge_serving_parts(verify_digests=False) binds each part by its size
                    identity = manifest.setdefault("export_identity", {})
                    identity["options"] = identity.get("options", {}) | dict(verify_digests=False)
                    manifest["merged_from"] = [dict(index=0, path="part-0", output_sizes={
                        name.removeprefix("part-00000-"): 1 for name in binding["files"]})]
                binding["manifest_sha256"] = _replace(root, MANIFEST, manifest)["sha256"]
            else:
                config = _json(root / CONFIG)
                if case == "source-config":
                    config["rms_norm_eps"] = 1.0
                else:
                    config["quantization_config"]["ignore"] = [HEAD]
                binding["config_sha256"] = _replace(root, CONFIG, config)["sha256"]
            arm["binding"] = _replace(tmp_path, ref, binding)
    elif case == "export-image":  # #6184: one export was made for another serving image than the prices
        ref = spec["exports"][0]["binding"]["path"]
        spec["exports"][0]["binding"] = _replace(tmp_path, ref, _json(tmp_path / ref) | {"image": "other.example/image@sha256:" + "0" * 64})
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec)
    assert error in capsys.readouterr().err
    assert not (tmp_path / "hf").exists()


@pytest.mark.parametrize("module, fmt, key, value", [
    (HEAD, FORMATS[0], "operative_scales", {"dense": 1.0}),
    (BODY, FORMATS[0], "operative_scales", {"w13": 1.0, "w2": 0.25}),
    (HEAD, FORMATS[2], "roles_sha256", "0" * 64),
])
def test_package_binds_frame_identity_to_prices(tmp_path, monkeypatch, capsys, module, fmt, key, value):
    fixed_head = fmt == FORMATS[2]
    spec = _make_campaign(tmp_path, monkeypatch, fixed_head=fixed_head)
    if fixed_head:
        root = _package(tmp_path, spec, name="valid-fixed")
        shard = "lm-head-tessera_bf16_k1_r1024.safetensors"
        assert _json(root / "main" / WEIGHT_INDEX)["weight_map"][HEAD + ".wire_bytes"] == shard
        catalog = _open(root)
        catalog.table["fixed_formats"][shard] = FORMATS[0]
        raw = codec.encoded(catalog.table)
        with pytest.raises(ValueError, match="a16 excludes a fixed frame format"):
            CheckpointCatalog(codec.encoded(catalog.index | {"sensitivity_sha256": bytes_sha256hex(raw)}), raw)
    for refs in spec["variants"].values():
        prices = _json(tmp_path / refs["prices"]["path"])
        prices["frames"][f"{fmt}/{module}"][key] = value
        refs["prices"] = _replace(tmp_path, refs["prices"]["path"], prices)
        summary = _json(tmp_path / refs["summary"]["path"])
        summary["prices_sha256"] = refs["prices"]["sha256"]
        refs["summary"] = _replace(tmp_path, refs["summary"]["path"], summary)
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec)
    assert f"export frame identity differs from prices at {module}/{fmt}" in capsys.readouterr().err
    assert not (tmp_path / "hf").exists()


def test_pure_text_tier_is_a_native_revision(tmp_path, monkeypatch):
    spec = _make_campaign(tmp_path, monkeypatch, pure_text=True)
    root = _package(tmp_path, spec)
    upload = verify_revision_trees(root)
    assert "blackwell-min" in upload
    assert "vision-00001.safetensors" not in upload["catalog"]
    assert _json(root / "main" / MANIFEST)["required_engine_args"] == []


@pytest.mark.parametrize("fixed", ["fixed_head", "fixed_body"])
@pytest.mark.parametrize("fmt", FORMATS[:2])
def test_a16_refuses_fixed_tessera4_and_tessera8(tmp_path, monkeypatch, capsys, fixed, fmt):
    spec = _make_campaign(tmp_path, monkeypatch, fixed_format=fmt, **{fixed: True})
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec)
    assert "a16 excludes fixed format" in capsys.readouterr().err
    assert not (tmp_path / "hf").exists()


def test_package_refuses_renamed_fixed_head(tmp_path, monkeypatch, capsys):
    spec = _make_campaign(tmp_path, monkeypatch, fixed_head=True)
    replacement = "language_model.unused_projection"
    for arm in spec["exports"]:
        root = tmp_path / arm["checkpoint"]
        shard = root / "model.safetensors"
        tensors = load_file(shard)
        old_wire, new_wire = HEAD + ".wire_bytes", replacement + ".wire_bytes"
        tensors[new_wire] = tensors.pop(old_wire)
        save_file(tensors, shard)
        config, manifest = (_json(root / name) for name in (CONFIG, MANIFEST))
        groups = config["quantization_config"]["config_groups"]
        groups[replacement] = groups.pop(HEAD) | {"targets": [replacement]}
        modules = manifest["modules"]
        modules[replacement] = modules.pop(HEAD)
        ref = arm["binding"]["path"]
        binding = _json(tmp_path / ref)
        binding["config_sha256"] = _replace(root, CONFIG, config)["sha256"]
        binding["manifest_sha256"] = _replace(root, MANIFEST, manifest)["sha256"]
        binding["files"][shard.name] = file_sha256hex(shard)
        binding["tensors"][new_wire] = binding["tensors"].pop(old_wire)
        arm["binding"] = _replace(tmp_path, ref, binding)
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec)
    assert "producer module differs from the plan" in capsys.readouterr().err
    assert not (tmp_path / "hf").exists()


def _invalid_embedding(path):
    data = path.read_bytes()
    end = 8 + int.from_bytes(data[:8], "little")
    header = campaign_json(data[8:end])
    header[FIXED]["shape"] = [2, 3]
    raw = codec.encoded(header)
    return len(raw).to_bytes(8, "little") + raw + data[end:]


def test_package_refuses_invalid_passthrough_shape(tmp_path, monkeypatch, capsys):
    spec = _make_campaign(tmp_path, monkeypatch)
    for arm in spec["exports"]:
        shard = tmp_path / arm["checkpoint"] / "model.safetensors"
        shard.write_bytes(_invalid_embedding(shard))
        ref = arm["binding"]["path"]
        binding = _json(tmp_path / ref)
        binding["files"][shard.name] = file_sha256hex(shard)
        arm["binding"] = _replace(tmp_path, ref, binding)
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec)
    assert "invalid safetensors" in capsys.readouterr().err
    assert not (tmp_path / "hf").exists()


@pytest.mark.parametrize("tensor, fixed", [
    (HEAD + ".wire_bytes", {"fixed_head": True}),
    (EXPERTS[0] + ".wire", {"fixed_body": True}),
    (EXPERTS[0] + ".input_global_scale", {}),
])
def test_package_refuses_changed_frame_tensors(tmp_path, monkeypatch, capsys, tensor, fixed):
    spec = _make_campaign(tmp_path, monkeypatch, **fixed)
    root = _package(tmp_path, spec, name="valid")
    assert tensor in _json(root / "main" / WEIGHT_INDEX)["weight_map"]
    scale = tensor.endswith(".input_global_scale")
    for arm in spec["exports"][:1] if scale else spec["exports"]:
        path = tmp_path / arm["checkpoint"] / "model.safetensors"
        tensors = load_file(path)
        if scale:
            tensors[tensor][0] = np.float32(1)
        else:
            tensors[tensor][-1] ^= np.uint8(0x80)
        save_file(tensors, path)
        ref = arm["binding"]
        binding = _json(tmp_path / ref["path"])
        binding["files"][path.name] = file_sha256hex(path)
        arm["binding"] = _replace(tmp_path, ref["path"], binding)
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec)
    assert ("manifest input_global_scale" if scale else "wire frame differs from priced roles") in capsys.readouterr().err
    assert not (tmp_path / "hf").exists()


def test_wire_head_refuses_mtp(tmp_path, monkeypatch, capsys):
    spec = _make_campaign(tmp_path, monkeypatch, pure_text=True, text_mtp=True)
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec, name="invalid-mtp")
    assert "passthrough lm_head" in capsys.readouterr().err
    assert not (tmp_path / "invalid-mtp").exists()
    spec["optional_resident_bytes"]["mtp"] = None
    root = _package(tmp_path, spec)
    catalog = _open(root)
    choice = catalog.select(gb_bytes("23"), "blackwell")
    assert _json(root / "main" / CONFIG)["num_nextn_predict_layers"] == 0
    assert "mtp-00001.safetensors" in catalog.shards
    with pytest.raises(ValueError, match="passthrough lm_head"):
        catalog.select(gb_bytes("23"), "blackwell", mtp=True)
    catalog.components["mtp"].update(refusal=None, resident_bytes=22)
    with pytest.raises(ValueError, match="passthrough lm_head"):
        catalog.select(gb_bytes("23"), "blackwell", mtp=True)
    forged = choice._replace(mtp=True, shards=(*choice.shards, "mtp-00001.safetensors"))
    with pytest.raises(ValueError, match="passthrough lm_head"):
        catalog.materialize(forged, (root / "catalog").joinpath, tmp_path / "mtp")
    assert not (tmp_path / "mtp").exists()


@pytest.mark.parametrize("damage", ["missing-shard", "missing-revision", "dangling-manifest", "bad-template",
                                   "quant-method", "serving-gate", "lanes", "totals", "weight-metadata",
                                   "source-config", "ignored-target", "unfinished-part"])
def test_verify_refuses_consistently_repinned_damage(packaged, damage):
    root = packaged()
    upload = _json(root / UPLOAD_PLAN)
    paths = upload["revisions"]["main"]
    if damage == "missing-shard":
        shard = _json(root / "main" / WEIGHT_INDEX)["weight_map"][EXPERTS[0] + ".wire"]
        (root / "main" / shard).unlink()
        del paths[shard]
    elif damage == "missing-revision":
        tier = "blackwell-min-vl"
        for filename in upload["revisions"].pop(tier):
            (root / tier / filename).unlink()
        (root / tier).rmdir()
    elif damage != "bad-template":
        filename = CONFIG if damage in {"quant-method", "source-config", "ignored-target"} else (
            WEIGHT_INDEX if damage == "weight-metadata" else MANIFEST)
        path = root / "main" / filename
        doc = _json(path)
        if damage == "dangling-manifest":
            doc["modules"][BODY]["roles"][0]["wire"] = "missing.wire"
        elif damage == "quant-method":
            doc["quantization_config"]["quant_method"] = "awq"
        elif damage == "source-config":
            doc["text_config"]["rms_norm_eps"] = 1.0
        elif damage == "ignored-target":
            doc["quantization_config"]["ignore"] = [HEAD]
        elif damage == "unfinished-part":
            doc["export_partition"] = dict(index=0, count=2)
        elif damage == "serving-gate":
            doc["serving_gate"]["allow_unserveable"] = True
        elif damage == "lanes":
            doc["requires_lanes"] = ["unknown"]
        elif damage == "totals":
            doc["totals"]["checkpoint_bytes"] = 0
        else:
            doc["metadata"]["extra"] = 1
        path.unlink()
        ref = _replace(path.parent, path.name, doc)
        paths[path.name] = dict(bytes=ref["byte_count"], sha256=ref["sha256"])
    else:
        path = root / "main" / "chat_template.jinja"
        path.unlink()
        ref = write(path.parent, path.name, b"{% if ")
        paths[path.name] = dict(bytes=ref["byte_count"], sha256=ref["sha256"])
    _replace(root, UPLOAD_PLAN, upload)
    with pytest.raises(ValueError, match="shard|revision|manifest|asset"):
        verify_revision_trees(root)


@pytest.mark.parametrize("case, error", [
    ("zero", "positive resident bytes"),
    ("positive", "optional residency differs from the catalog pin"),
    ("tier", "a16-min resident bytes differ from its frontier point"),
])
def test_catalog_open_and_verify_bind_residency(packaged, case, error):
    root = packaged(tied=True)
    catalog = _open(root)
    choice = catalog.select(50_000_000_000, "a16", vision=True)
    assert "vision-00001.safetensors" in choice.shards
    assert choice.resident_bytes - catalog.select(50_000_000_000, "a16").resident_bytes == 10
    if case == "tier":
        catalog.index["tiers"]["a16-min"]["resident_bytes"] -= 1
    else:
        catalog.components["vision"]["resident_bytes"] = 0 if case == "zero" else 1
    sensitivity = codec.encoded(catalog.table)
    catalog.index["sensitivity_sha256"] = bytes_sha256hex(sensitivity)
    index = codec.encoded(catalog.index)
    upload = _json(root / UPLOAD_PLAN)
    for name, raw in ((SENSITIVITY, sensitivity), (INDEX, index)):
        path = root / "catalog" / name
        path.unlink()
        path.write_bytes(raw)
        upload["revisions"]["catalog"][name] = dict(bytes=len(raw), sha256=bytes_sha256hex(raw))
    _replace(root, UPLOAD_PLAN, upload)
    with pytest.raises(ValueError, match=error):
        _open(root)
    with pytest.raises(ValueError, match=error):
        verify_revision_trees(root)


@pytest.mark.parametrize("damage, error", [
    ("config", "source config differs from the spec"),
    ("fixed", "fixed source inventory differs from the spec"),
    ("backings", "resident backings differ from the spec"),
    ("optional", "optional residency differs from the spec"),
])
def test_verify_reauthenticates_external_spec(packaged, capsys, damage, error):
    root = packaged(tied=True)
    spec = root.parent / "hf.json"
    main([str(root), "verify", "--spec", str(spec)])
    assert "Verified" in capsys.readouterr().out
    recipe = _json(root / "catalog" / SERVING)
    if damage == "config":
        recipe["config"]["text_config"]["rms_norm_eps"] = 1.0
        recipe["config_sha256"] = codec.sha256(recipe["config"])
    elif damage == "fixed":
        recipe["fixed_source"]["tensors"][FIXED][2] = "a" * 64
    elif damage == "backings":
        recipe["resident_backings"][0][1] -= 1
    else:
        receipt = _json(root.parent / "vision-residency.json")
        census = _json(root.parent / receipt["enabled_census"]["path"])
        census["resident_cuda_bytes"] += 1
        census["backings"][-1]["byte_count"] += 1
        receipt["enabled_census"] = _replace(root.parent, receipt["enabled_census"]["path"], census)
        spec_doc = _json(spec)
        spec_doc["optional_resident_bytes"]["vision"] = _replace(root.parent, "vision-residency.json", receipt)
        _replace(root.parent, spec.name, spec_doc)
    _repin_catalog_recipe(root, recipe)
    with pytest.raises(ValueError, match=error):
        verify_revision_trees(root, spec=spec)


@pytest.mark.parametrize("tensor, fixed, repin_recipe", [
    (HEAD + ".wire_bytes", {"fixed_head": True}, False),
    (EXPERTS[0] + ".wire", {"fixed_body": True}, False),
    (EXPERTS[0] + ".input_global_scale", {}, False),
    (EXPERTS[0] + ".input_global_scale", {}, True),
])
def test_verify_checks_physical_frames_after_catalog_repin(packaged, tensor, fixed, repin_recipe):
    root = packaged(**fixed)
    catalog = root / "catalog"
    shard = _json(root / "main" / WEIGHT_INDEX)["weight_map"][tensor]
    path = catalog / shard
    tensors = load_file(path)
    scale = tensor.endswith(".input_global_scale")
    if scale:
        tensors[tensor][0] = np.float32(1)
    else:
        tensors[tensor][-1] ^= np.uint8(0x80)
    path.unlink()
    save_file(tensors, path)
    upload = _json(root / UPLOAD_PLAN)
    files = upload["revisions"]["catalog"]
    files[shard] = dict(bytes=path.stat().st_size, sha256=file_sha256hex(path))
    sensitivity = _json(catalog / SENSITIVITY)
    sensitivity["shards"][shard] = files[shard]
    index = _json(catalog / INDEX)
    if repin_recipe:
        recipe = _json(catalog / SERVING)
        recipe["shards"][shard]["modules"][BODY]["roles"][0]["input_global_scale"] = 1.0
        (catalog / SERVING).unlink()
        ref = _replace(catalog, SERVING, recipe)
        files[SERVING] = dict(bytes=ref["byte_count"], sha256=ref["sha256"])
        index["serving_sha256"] = ref["sha256"]
    for name, doc in ((SENSITIVITY, sensitivity), (INDEX, index)):
        (catalog / name).unlink()
        ref = _replace(catalog, name, doc)
        files[name] = dict(bytes=ref["byte_count"], sha256=ref["sha256"])
        if name == SENSITIVITY:
            index["sensitivity_sha256"] = ref["sha256"]
    _replace(root, UPLOAD_PLAN, upload)
    error = ("identities differ from priced frames" if repin_recipe else
             "manifest input_global_scale" if scale else "wire frame differs from priced roles")
    with pytest.raises(ValueError, match=error):
        verify_revision_trees(root)


@pytest.mark.parametrize("damage,error", [
    ("base-fixed.safetensors", "invalid safetensors"),
    ("tokenizer.json", "tokenizer failed to encode"),
    ("processor_config.json", "image_processor"),
])
def test_verify_refuses_repinned_invalid_loader_inputs(packaged, damage, error):
    root = packaged()
    catalog = root / "catalog"
    path = catalog / damage
    if damage.endswith(".safetensors"):
        raw = _invalid_embedding(path)
    else:
        doc = _json(path)
        if damage == "tokenizer.json":
            doc["model"]["unk_token"] = "absent-from-vocabulary"
        else:
            doc["processor_class"] = "TokenizersBackend"
        raw = codec.encoded(doc)
    path.unlink()
    path.write_bytes(raw)
    _repin_catalog_recipe(root, _json(catalog / SERVING), damage)
    with pytest.raises(ValueError, match=error):
        verify_revision_trees(root)


@pytest.mark.parametrize("case", ["added", "special", "ordinary", "eos", "config"])
def test_verify_refuses_repinned_text_ids(packaged, case):
    root = packaged()
    catalog = root / "catalog"
    recipe = _json(catalog / SERVING)
    path = catalog / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(path))
    if case == "config":
        recipe["config"]["text_config"]["vocab_size"] = 1
    elif case == "eos":
        recipe["config"]["eos_token_id"] = [1, 2]
    elif case == "special":
        tokenizer.add_special_tokens(["<image>"])
    else:
        tokenizer.add_tokens(["late"])
        if case == "ordinary":
            recipe["config"]["image_token_id"] = 2
    recipe["config_sha256"] = codec.sha256(recipe["config"])
    path.unlink()
    tokenizer.save(str(path))
    _repin_catalog_recipe(root, recipe, path.name)
    limit = 1 if case == "config" else 2
    with pytest.raises(ValueError, match=f"text token ID {limit} exceeds {limit} usable vocabulary rows"):
        verify_revision_trees(root)


@pytest.mark.parametrize("case, error", [
    ("symlink", "regular file"), ("empty", "requires main and catalog"),
    ("main", "missing required files in revision main"), ("catalog", "missing required files in revision catalog"),
])
def test_verify_requires_regular_plan_and_loader_roster(tmp_path, case, error):
    plan = tmp_path / UPLOAD_PLAN
    if case == "symlink":
        target = tmp_path / "elsewhere.json"
        target.write_text("{}")
        plan.symlink_to(target)
    else:
        revisions = {name: {} for name in ("main", "catalog")} if case != "empty" else {}
        if case == "main":
            revisions["catalog"] = dict.fromkeys((INDEX, SENSITIVITY, SERVING), {})
        elif case == "catalog":
            revisions["main"] = dict.fromkeys((CONFIG, WEIGHT_INDEX, MANIFEST, INDEX, SENSITIVITY, REVISION_README), {})
        _replace(tmp_path, UPLOAD_PLAN, dict(schema=f"{SCHEMA}.upload.v1", revisions=revisions))
    with pytest.raises(ValueError, match=error):
        verify_revision_trees(tmp_path)


def test_catalog_import_keeps_serving_stack_unloaded(packaged):
    root = packaged(tied=True) / "catalog"
    subprocess.run([sys.executable, "-c", """
import sys
from prismaquant.pact_checkpoint_catalog import CheckpointCatalog
assert "importlib.metadata" not in sys.modules
assert "pathlib" not in sys.modules
assert not {"torch", "vllm", "tessera"}.intersection(sys.modules)
with open(sys.argv[1], "rb") as index, open(sys.argv[2], "rb") as table:
    catalog = CheckpointCatalog(index.read(), table.read())
assert catalog.select(min(catalog.resident["blackwell"]), "gb10").formats
assert not {"torch", "vllm"}.intersection(sys.modules)
import prismaquant.pact_campaign_package

loaded = {name for name in sys.modules if name == "tessera.serving" or name.startswith("tessera.serving.")}
assert not loaded, loaded
""", str(root / INDEX), str(root / SENSITIVITY)], check=True, timeout=30)


@pytest.mark.parametrize(("edition", "targets"), [
    ("a16", "a16 sm_80 sm_86 ampere gfx1100 gfx1151 rdna3 rdna3.5 apple-silicon m1 m2 m3 m4"),
    ("fp8", "fp8 sm_89 ada sm_90 hopper gfx1201 rdna4 gfx942 cdna3 m5"),
    ("blackwell", "blackwell sm_100 sm_120 sm_121 gb10"),
])
def test_platform_targets_resolve_and_select(packaged, capsys, edition, targets):
    root = packaged()
    capsys.readouterr()
    for target in targets.upper().split():
        assert resolve_platform_tier(target) == edition
    for args in (["--edition", edition], ["--platform", target]):
        main([str(root), "select", "--budget", "30", *args])
        result = campaign_json(capsys.readouterr().out)
        assert result["edition"] == edition
        assert result["loss_ticks"] == 0


@pytest.mark.parametrize("target", ["int8", "sm_999", "universal", "gfx1200"])
def test_platform_targets_refuse_unknown(tmp_path, capsys, target):
    with pytest.raises(ValueError, match="unknown platform"):
        resolve_platform_tier(target)
    with pytest.raises(SystemExit, match="2"):
        main([str(tmp_path), "select", "--budget", "30", "--platform", target])
    assert "--platform" in capsys.readouterr().err


def test_catalog_rejects_invalid_host_payload_bytes(packaged):
    catalog = _open(packaged(tied=True))
    for invalid in (True, -1, 1.0, "1", None):
        catalog.components["ple"]["payload_bytes"] = invalid
        raw = codec.encoded(catalog.table)
        with pytest.raises(ValueError, match="PLE payload_bytes must be an integer"):
            CheckpointCatalog(codec.encoded(catalog.index | {"sensitivity_sha256": bytes_sha256hex(raw)}), raw)


def test_selector_rejects_invalid_pins_and_json(packaged, capsys):
    root = packaged(tied=True, pure_text=True)
    path = root / "catalog"
    index, data = ((path / name).read_bytes() for name in (INDEX, SENSITIVITY))
    catalog = CheckpointCatalog(index, data, index_sha256=bytes_sha256hex(index))
    assert catalog.select(gb_bytes("24"), "a16").formats == (FORMATS[2],)
    with pytest.raises(ValueError, match="index: SHA-256 differs"):
        CheckpointCatalog(index, data, index_sha256="0" * 64)
    with pytest.raises(ValueError, match="sensitivity: SHA-256 differs"):
        CheckpointCatalog(index, data + b" ")
    with pytest.raises(ValueError, match="sensitivity must be a non-empty string"):
        CheckpointCatalog(codec.encoded(catalog.index | {"sensitivity_sha256": None}), data)
    for field, error in ((b'"schema":false,', "duplicate field schema"), (b'"extra":NaN,', "invalid number NaN")):
        broken = b"{" + field + data[1:]
        with pytest.raises(ValueError, match=error):
            CheckpointCatalog(codec.encoded(catalog.index | {"sensitivity_sha256": bytes_sha256hex(broken)}), broken)
    for name, digest in (("asset/extra.json", "0" * 64), ("extra.json", "A" * 64)):
        assets = catalog.table["assets"] | {name: {"bytes": 1, "sha256": digest}}
        broken = codec.encoded(catalog.table | {"assets": assets})
        with pytest.raises(ValueError, match="invalid file identity"):
            CheckpointCatalog(codec.encoded(catalog.index | {"sensitivity_sha256": bytes_sha256hex(broken)}), broken)
    with pytest.raises(SystemExit, match="2"):
        main([str(root), "select", "--budget", "24", "--edition", "a16", "--platform", "SM_80"])
    assert "requires one of --edition and --platform" in capsys.readouterr().err


def test_library_select_requires_the_pinned_runtime_for_a_device(packaged, monkeypatch):
    from prismaquant import pact_checkpoint_catalog as selector

    catalog, budget = _open(packaged()), gb_bytes("30")
    native = catalog.select(budget, "sm_121")
    monkeypatch.setattr(selector, "platform_contract", lambda: (b"another runtime", {}))
    with pytest.raises(ValueError, match="installed Tessera"):
        catalog.select(budget, "sm_121")
    assert catalog.select(budget, "blackwell") == native  # an edition name makes no device claim


@pytest.mark.parametrize("serving_pin", [None, "g" * 64])
def test_select_and_diff_require_valid_serving_pin(packaged, capsys, serving_pin):
    root = packaged(tied=True, pure_text=True)
    catalog = root / "catalog"
    index = _json(catalog / INDEX)
    (catalog / SERVING).unlink()
    commands = (["select", "--budget", "24", "--platform", "apple-silicon"], ["diff", "a16-min", "fp8-min"])
    capsys.readouterr()
    for args in commands:
        main([str(root), *args])
        assert campaign_json(capsys.readouterr().out)
    (catalog / INDEX).unlink()
    _replace(catalog, INDEX, index | {"serving_sha256": serving_pin})
    error = "serving must be a non-empty string" if serving_pin is None else "serving has an invalid value"
    for args in commands:
        with pytest.raises(SystemExit, match="2"):
            main([str(root), *args])
        output = capsys.readouterr()
        assert not output.out and error in output.err


@pytest.mark.parametrize(("family", "rate"), [
    (BF, 9999), *((family, rate) for family in (FP8, FP4) for rate in (2560, 3072, 3584)),
    ("TESSERA_INT8_K1", 1024),
])
def test_catalog_rejects_formats_outside_platform_bounds(packaged, family, rate):
    root = packaged(tied=True, pure_text=True)
    catalog = _open(root)
    formats = [f"{family}_R{rate}" if fmt.startswith(family + "_R") else fmt for fmt in catalog.formats]
    if formats == catalog.formats:
        formats[-1] = f"{family}_R{rate}"
    raw = codec.encoded(catalog.table | {"formats": sorted(formats)})
    with pytest.raises(ValueError, match="unknown catalog format"):
        CheckpointCatalog(codec.encoded(catalog.index | {"sensitivity_sha256": bytes_sha256hex(raw)}), raw)


DENSE = "model.layers.0.self_attn.qkv_proj"
T2 = "@e2m1_group16_ue4m3_dynamic_t2"


def _dense_rates(q, k, family=BF):
    return {DENSE.replace("qkv_proj", role): f"{family}_R{rate}"
            for role, rate in (("q_proj", q), ("k_proj", k))}


def _qwen_plan(tmp_path, fixed_head=False):
    model = tmp_path / "model"
    arch = "Qwen4MoeForConditionalGeneration"
    config = dict(architectures=[arch], model_type="qwen4_moe", num_hidden_layers=1,
                  hidden_size=256, vocab_size=512, tie_word_embeddings=False)
    write(model, "config.json", codec.encoded(config))
    attn = "model.language_model.layers.0.self_attn"
    tensors = {f"{attn}.{role}.weight": torch.zeros((256, 256), dtype=torch.bfloat16)
               for role in ("q_proj", "k_proj", "v_proj")}
    tensors.update({key: torch.zeros((512, 256), dtype=torch.bfloat16)
                    for key in ("lm_head.weight", "model.language_model.embed_tokens.weight")})
    save_torch_file(tensors, model / "model.safetensors")
    planner = dict(model="model", lane="tessera", tensor_parallel=1, candidate_formats={"dense": [FORMATS[-1]]},
                   environment={"serving": {"image": QWEN4_IMAGE}})
    if fixed_head:
        planner["fixed_wire_manifest"] = {"lm_head": FORMATS[-1]}
    else:
        planner["candidate_formats"]["lm_head"] = [FORMATS[-1]]
    build_campaign_plan(planner, tmp_path, tmp_path / "planned")
    planned = _json(tmp_path / "planned/plan_inputs.json")
    block, = planned["producer_modules"].keys() - {"lm_head"}
    producer, leaves = fused_module(f"{attn}.q_proj.weight", arch, config=config, tensor_names=set(tensors))
    assert planned["producer_modules"][block] == producer == f"{attn}.qkv_proj"
    assert planned["runtime_modules"][block] == "language_model.model.layers.0.self_attn.qkv_proj"
    assert (planned["producer_modules"]["lm_head"], planned["runtime_modules"]["lm_head"]) == ("lm_head", HEAD)
    assert ("lm_head" in planned["fixed_members"]) == fixed_head
    units = {tensor: unit for unit, tensor in planned["source_keys"].items()}
    mixed = {units[tensor]: f"{FP8}_R{1088 if tensor.endswith('.q_proj.weight') else 1024}" for tensor in leaves}
    return planned, block, mixed


@pytest.mark.parametrize(("damage", "error"), [
    *((case, "producer module differs from the plan") for case in (
        "dense-target", "qwen-dense-head-target", "qwen-fixed-head-target", "uniform-dense-target",
        "uniform-routed-target", "fixed-target")),
    ("fixed-rate", "dense scheme differs from manifest"),
    ("stride-zero", "wire_stride must be positive"),
    ("stride-short", "wire_stride differs from the maximum wire length"),
    ("stride-long", "wire_stride differs from the maximum wire length"),
])
def test_package_and_verify_refuse_invalid_frames(tmp_path, monkeypatch, capsys, damage, error):
    routed = damage.startswith("stride-") or damage == "uniform-routed-target"
    qwen = damage.startswith("qwen-")
    block = BODY if routed else DENSE if qwen or "dense-target" in damage else HEAD
    mixed = (_dense_rates(1088, 1088 if damage == "uniform-dense-target" else 1024, FP8) if block == DENSE else
             {f"{BODY}.{expert}.{role}": f"{FP8}_R{q}"
              for expert, rates in enumerate(((1088, 1088, 1024), (1024, 1024, 1088)))
              for role, q in zip(("gate_proj", "up_proj", "down_proj"), rates)} if damage.startswith("stride-") else None)
    fixed_head = block == HEAD or damage == "qwen-fixed-head-target"
    planned = None
    if qwen:
        planned, block, mixed = _qwen_plan(tmp_path, fixed_head)
    native = planned["producer_modules"][block] if qwen else block
    spec = _make_campaign(tmp_path, monkeypatch, mixed=mixed, body=block if mixed else BODY,
                          fixed_head=fixed_head, planned=planned)
    root = _package(tmp_path, spec, "valid")
    verify_revision_trees(root)
    if qwen:
        recipes = _json(root / "catalog" / SERVING)["shards"].values()
        owners = {name: row.get("runtime_module", name) for row in recipes for name in row["modules"]}
        assert owners == {native: planned["runtime_modules"][block], HEAD: HEAD}
        block, native = "lm_head", HEAD
        manifest = _json(root / "main" / MANIFEST)
        assert manifest["modules"][HEAD]["roles"][0]["tensor"] == "lm_head.weight"
        assert HEAD + ".wire_bytes" in _json(root / "main" / WEIGHT_INDEX)["weight_map"]
        targets = [row["targets"] for row in _json(root / "main" / CONFIG)["quantization_config"]["config_groups"].values()]
        assert [HEAD] in targets and ["lm_head"] not in targets
    capsys.readouterr()

    def edit(modules, groups, tensors):
        scheme = groups[native]["scheme"]
        if damage.endswith("-target"):
            wrong = "lm_head" if qwen else "language_model.unused_projection" if block == HEAD else native.replace(".0.", ".1.")
            modules[wrong] = modules.pop(native)
            groups[wrong] = groups.pop(native) | {"targets": [wrong]}
            for name in tuple(tensors):
                if name.startswith(native + "."):
                    tensors[wrong + name[len(native):]] = tensors.pop(name)
            if routed:
                for role in modules[wrong]["roles"]:
                    role["wire"] = wrong + role["wire"][len(native):]
        elif routed:
            group = scheme["groups"]["w13"]
            stride = group["wire_stride"]
            group["wire_stride"] = {"stride-zero": 0, "stride-short": stride - 1, "stride-long": stride + 1}[damage]
        else:
            scheme["q256"] = 3072

    arm = spec["exports"][-1]
    arm_root = tmp_path / arm["checkpoint"]
    binding = _json(tmp_path / arm["binding"]["path"])
    export_config, export_manifest = (_json(arm_root / name) for name in (CONFIG, MANIFEST))
    blob = arm_root / "model.safetensors"
    tensors = load_file(blob)
    edit(export_manifest["modules"], export_config["quantization_config"]["config_groups"], tensors)
    save_file(tensors, blob)
    binding.update(config_sha256=_replace(arm_root, CONFIG, export_config)["sha256"],
                   manifest_sha256=_replace(arm_root, MANIFEST, export_manifest)["sha256"],
                   files={blob.name: file_sha256hex(blob)}, tensors=dict.fromkeys(tensors, blob.name))
    arm["binding"] = _replace(tmp_path, arm["binding"]["path"], binding)
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec)
    assert error in capsys.readouterr().err
    assert not (tmp_path / "hf").exists()

    catalog = root / "catalog"
    recipe = _json(catalog / SERVING)
    opened = _open(root)
    fmt = block_format_key(mixed) if mixed and not qwen else FORMATS[2]
    shard = (next(iter(opened.fixed_formats)) if fixed_head else
             next(opened.names[s] for i, s, *_ in opened.table["blocks"][block] if opened.formats[i] == fmt))
    row = recipe["shards"][shard]
    tensors = load_file(catalog / shard)
    edit(row["modules"], row["groups"], tensors)
    row["tensors"] = sorted(tensors)
    (catalog / shard).unlink()
    save_file(tensors, catalog / shard)
    _repin_catalog_recipe(root, recipe, shard)
    verify_error = ("routed expert wire differs from the storage map" if damage == "uniform-routed-target" else
                    "verified frame identities differ from priced frames" if damage.endswith("-target") else error)
    with pytest.raises(ValueError, match=verify_error):
        verify_revision_trees(root)


def _repin_catalog_recipe(root, recipe, shard=None, *, opened=None):
    catalog = root / "catalog"
    upload = _json(root / UPLOAD_PLAN)
    sensitivity, index = (opened.table, opened.index) if opened else (_json(catalog / SENSITIVITY), _json(catalog / INDEX))
    files = upload["revisions"]["catalog"]
    if shard is not None:
        table = sensitivity["assets" if shard in sensitivity["assets"] else "shards"]
        files[shard] = table[shard] = dict(bytes=(catalog / shard).stat().st_size, sha256=file_sha256hex(catalog / shard))
    for name, doc, key in ((SERVING, recipe, "serving_sha256"), (SENSITIVITY, sensitivity, "sensitivity_sha256"),
                           (INDEX, index, None)):
        (catalog / name).unlink()
        ref = _replace(catalog, name, doc)
        files[name] = dict(bytes=ref["byte_count"], sha256=ref["sha256"])
        if key is not None:
            index[key] = ref["sha256"]
    _replace(root, UPLOAD_PLAN, upload)


def test_catalog_parallel_dimensions_are_exact_integers(packaged):
    root = packaged()
    catalog = _open(root)
    assert catalog.parallelism == {"tp_size": 1}
    raw = (root / "catalog" / SENSITIVITY).read_bytes()
    for key, value in product(("tp_size", "ep_size", "world_size"), (True, False, -1, 0, 1.0, "1")):
        with pytest.raises(ValueError, match="parallelism"):
            CheckpointCatalog(codec.encoded(catalog.index | dict(parallelism={"tp_size": 1, key: value})), raw)
    for world in (1, 3):
        parallel = dict(tp_size=1, ep_size=2, world_size=world)
        with pytest.raises(ValueError, match="world_size"):
            CheckpointCatalog(codec.encoded(catalog.index | dict(parallelism=parallel)), raw)


@pytest.mark.parametrize("tp,explicit", [(1, False), (1, True), (2, False), (2, True)])
def test_routed_catalog_replays_every_expert_rank(packaged, tmp_path, tp, explicit):
    from prismaquant.pact_campaign_package import _publish_revisions
    from prismaquant.pact_checkpoint_catalog import catalog_tiers

    root = packaged()
    catalog = _open(root)
    recipe = _json(root / "catalog" / SERVING)
    offsets = [17, 0] if tp == 1 else [17, 0, 3, 8]
    parallel = dict(tp_size=tp, ep_size=2)
    if explicit:
        parallel["world_size"] = len(offsets)
    catalog.index["parallelism"] = recipe["manifest"]["parallelism"] = parallel
    backings = recipe["resident_backings"]
    for row in backings:
        row[1] = [row[1] - delta if not row[0] else row[1] for delta in offsets]
    vectors = catalog.table["resident_by_rank"] = {
        codec.sha256(catalog.select(budget, edition).formats): [budget - d for d in offsets]
        for edition, budgets in catalog.resident.items() for budget in budgets}
    catalog.index["resident_backings_sha256"] = codec.sha256(backings)
    _repin_catalog_recipe(root, recipe, opened=catalog)
    catalog = _open(root)
    directory = tmp_path / "catalog"
    _copy_linked(root / "catalog", directory)
    _, choices, _ = catalog_tiers(catalog, {}, {})
    native = {k: choices[k] for k, tier in catalog.index["tiers"].items() if tier["native_revision"]}
    native["main"] = choices[catalog.index["flagship"]]
    _publish_revisions(tmp_path, directory, catalog, recipe, native, {}, root, {}, None)
    assert verify_revision_trees(tmp_path) == _json(tmp_path / UPLOAD_PLAN)["revisions"]
    fit = _json(tmp_path / "main" / MANIFEST)["totals"]["per_rank"]
    assert [r["total_bytes"] for r in fit["ranks"]] == [18_000_000_000 - d for d in offsets]
    assert f"--tensor-parallel-size {tp} --enable-expert-parallel" in (tmp_path / "main" / REVISION_README).read_text()

    if tp == 1 and not explicit:
        variable = next(row for shards, row in backings if shards)
        floor = next(row for shards, row in backings if not shards)
        for row, change, error in [(variable, [], "invalid resident census backing"), (floor, [floor[1] + 1], "fixed floor"),
                                   (variable, [variable[1] + 1], "frontier resident bytes"),
                                   (next(iter(vectors.values())), [1], "resident_by_rank")]:
            old, row[1:] = row[1:], change
            catalog.index["resident_backings_sha256"] = codec.sha256(backings)
            catalog.table["resident_by_rank"] = vectors
            _repin_catalog_recipe(tmp_path, recipe, opened=catalog)
            with pytest.raises(ValueError, match=error):
                verify_revision_trees(tmp_path)
            row[1:] = old


@pytest.mark.parametrize("damage", ["missing", "wrong-size", "wrong-type", "reshape", "values"])
def test_package_and_verify_require_fixed_text_bytes(tmp_path, monkeypatch, capsys, damage):
    norm = "model.language_model.norm.weight"
    original = np.array([[1, 2], [3, 4]], dtype=np.float16)
    spec = _make_campaign(tmp_path, monkeypatch, fixed_text={FIXED: original, norm: np.zeros(2, dtype=np.float16)})
    root = _package(tmp_path, spec, "valid")
    assert {FIXED, norm} <= _json(root / "main" / WEIGHT_INDEX)["weight_map"].keys()
    reason = "roster or byte count" if damage in ("missing", "wrong-size") else "dtype, shape or content"
    error = f"fixed source tensor {reason} differs at {FIXED}"

    def damage_shard(path):
        data = load_file(path)
        if damage == "missing":
            del data[FIXED]
        elif damage == "wrong-size":
            data[FIXED] = data[FIXED][:1]
        else:
            data[FIXED] = {"wrong-type": original.astype(np.int16),
                           "reshape": original.reshape(1, 4), "values": np.zeros_like(original)}[damage]
        assert norm in data
        path.unlink()
        save_file(data, path)
        return data

    capsys.readouterr()
    for arm in spec["exports"]:
        file = tmp_path / arm["checkpoint"] / "model.safetensors"
        data = damage_shard(file)
        ref = arm["binding"]["path"]
        binding = _json(tmp_path / ref)
        binding.update(files={file.name: file_sha256hex(file)}, tensors=dict.fromkeys(data, file.name))
        arm["binding"] = _replace(tmp_path, ref, binding)
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec)
    assert error in capsys.readouterr().err
    assert not (tmp_path / "hf").exists()

    catalog = root / "catalog"
    recipe = _json(catalog / SERVING)
    shard = "base-fixed.safetensors"
    data = damage_shard(catalog / shard)
    size = sum(tensor.nbytes for tensor in data.values())
    recipe["shards"][shard].update(tensors=sorted(data), payload_bytes=size, passthrough_bytes=size)
    _repin_catalog_recipe(root, recipe, shard)
    with pytest.raises(ValueError, match=error):
        verify_revision_trees(root)


@pytest.mark.parametrize(("damage", "reason"), [
    ("missing", "module mapping differs from the block roster"),
    ("alias", "producer module differs from the source"),
    ("runtime", "duplicate runtime module owner"),
    ("producer", "duplicate producer module owner"),
    ("swap", "runtime module differs from the profile or construction census"),
])
def test_package_and_verify_require_qwen_block_owners(tmp_path, monkeypatch, capsys, damage, reason):
    planned, block, mixed = _qwen_plan(tmp_path)
    root = _package(tmp_path, _make_campaign(tmp_path, monkeypatch, planned=planned, body=block, mixed=mixed), "valid")
    recipe = _json(root / "catalog" / SERVING)
    assert recipe["block_owners"][block] == [planned["producer_modules"][block], planned["runtime_modules"][block]]
    capsys.readouterr()
    broken = tmp_path / "bad"
    if damage == "missing":
        del planned["producer_modules"][block]
        del recipe["block_owners"][block]
    elif damage == "alias":
        planned["producer_modules"][block] = planned["runtime_modules"][block]
        recipe["block_owners"][block][0] = planned["runtime_modules"][block]
    elif damage == "runtime":
        planned["runtime_modules"]["lm_head"] = planned["runtime_modules"][block]
        recipe["block_owners"]["lm_head"][1] = planned["runtime_modules"][block]
    elif damage == "producer":
        planned["producer_modules"]["lm_head"] = planned["producer_modules"][block]
        recipe["block_owners"]["lm_head"][0] = planned["producer_modules"][block]
    else:
        runtime = planned["runtime_modules"]
        runtime[block], runtime["lm_head"] = runtime["lm_head"], runtime[block]
        for key in (block, "lm_head"):
            native = recipe["block_owners"][key][0]
            recipe["block_owners"][key][1] = runtime[key]
            for row in recipe["shards"].values():
                if native in row["modules"]:
                    row["runtime_module"] = runtime[key]
    with pytest.raises(SystemExit, match="2"):
        _package(broken, _make_campaign(broken, monkeypatch, planned=planned, body=block, mixed=mixed))
    assert reason in capsys.readouterr().err
    assert not (broken / "hf").exists()
    _repin_catalog_recipe(root, recipe)
    with pytest.raises(ValueError, match="verified frame identities differ" if damage == "alias" else reason):
        verify_revision_trees(root)


@pytest.mark.parametrize("below_floor", [True, False])
def test_catalog_verifies_frontier_resident_against_census(packaged, below_floor):
    root = packaged(tied=True)
    catalog = _open(root)
    table, index = catalog.table, catalog.index
    table["frontiers"]["a16"][0][0] = 1 if below_floor else catalog.resident["a16"][0] - 1
    if not below_floor:
        loss = table["frontiers"]["a16"][0][1]
        for tier in index["tiers"].values():
            if tier["edition"] == "a16" and tier["loss_ticks"] == loss:
                tier["resident_bytes"] -= 1
    raw = codec.encoded(table)
    index["sensitivity_sha256"] = bytes_sha256hex(raw)
    upload = _json(root / UPLOAD_PLAN)
    for name, data in ((SENSITIVITY, raw), (INDEX, codec.encoded(index))):
        path = root / "catalog" / name
        path.unlink()
        path.write_bytes(data)
        upload["revisions"]["catalog"][name] = dict(bytes=len(data), sha256=bytes_sha256hex(data))
    _replace(root, UPLOAD_PLAN, upload)
    if below_floor:
        with pytest.raises(ValueError, match="invalid a16 frontier"):
            _open(root)
    with pytest.raises(ValueError, match="invalid a16 frontier" if below_floor else "resident bytes differ from the replayed census"):
        verify_revision_trees(root)


def test_plan_rejects_empty_file_backed_tables(tmp_path):
    _qwen_plan(tmp_path)
    spec = dict(model="model", lane="tessera", tensor_parallel=1, candidate_formats={"dense": [FORMATS[-1]]})
    with pytest.raises(ValueError, match="file_backed_tables must list"):
        build_campaign_plan(spec | dict(file_backed_tables=[]), tmp_path, tmp_path / "empty")


@pytest.mark.parametrize("rate", [2560, 3072, 3584, 3585, 4096])
def test_stage0_bf16_shares_platform_bounds(tmp_path, rate):
    _qwen_plan(tmp_path)
    fmt = f"{BF}_R{rate}"
    spec = dict(model="model", lane="tessera", tensor_parallel=1, candidate_formats={"dense": [fmt]})
    if rate <= 3584:
        out = tmp_path / "body"
        build_campaign_plan(spec, tmp_path, out)
        block, = _json(out / "topology.json")["blocks"]
        assert block["candidate_formats"] == [[fmt, fmt]]
    else:
        for update in ({}, {"candidate_formats": {"dense": [FORMATS[-1]], "lm_head": [fmt]}},
                       {"candidate_formats": {"dense": [FORMATS[-1]]}, "fixed_wire_manifest": {"lm_head": fmt}}):
            target = spec | update | {"environment": {"serving": {"image": QWEN4_IMAGE}}}
            with pytest.raises(ValueError, match=r"rate must be in \[256, 3584\]"):
                build_campaign_plan(target, tmp_path, tmp_path / "refused")
            assert not (tmp_path / "refused" / "topology.json").exists()


@pytest.mark.parametrize("rate", [896, 897, 1024])
def test_blackwell_fp4_uses_the_campaign_wire_bounds(tmp_path, monkeypatch, rate):
    from inspect import signature
    from prismaquant.pact_campaign_package import _edition_prices
    from prismaquant.tessera_formats import parse_tessera_format_name

    fmt = f"{FP4}_R{rate}"
    admitted = rate == 896 or "structure" in signature(parse_tessera_format_name).parameters
    _qwen_plan(tmp_path)
    request = dict(model="model", lane="tessera", tensor_parallel=1, candidate_formats={"dense": [fmt]})
    prices = {"members": {"block": ["unit"]}, "frames": {f"{fmt}/block": {"container_bytes": 10}}}
    schedule = {"blocks": [[dict(assignment={"unit": fmt}, wire_bytes=10, resident_bytes=[20], loss=2)]]}
    body_formats = (fmt if admitted else FORMATS[0], *FORMATS[1:])
    root = _package(tmp_path, _make_campaign(tmp_path, monkeypatch, tied=True, body_formats=body_formats))
    catalog = _open(root)
    budget = min(catalog.resident["blackwell"])
    if admitted:
        build_campaign_plan(request, tmp_path, tmp_path / "fp4")
        block, = _json(tmp_path / "fp4/topology.json")["blocks"]
        assert block["candidate_formats"] == [[fmt, fmt]]
        assert _edition_prices(prices, schedule, "blackwell") == {"block": {fmt: (10, 20, 2, {"unit": fmt})}}
        assert catalog.select(budget, "gb10").formats == (fmt,)
        verify_revision_trees(root)
        return

    with pytest.raises(ValueError, match="body_rate_q256"):
        build_campaign_plan(request, tmp_path, tmp_path / "fp4")
    with pytest.raises(ValueError, match="body_rate_q256"):
        _edition_prices(prices, schedule, "blackwell")
    raw = codec.encoded(catalog.table | {"formats": [fmt if f == FORMATS[0] else f for f in catalog.formats]})
    with pytest.raises(ValueError, match="unknown catalog format"):
        CheckpointCatalog(codec.encoded(catalog.index | {"sensitivity_sha256": bytes_sha256hex(raw)}), raw)


def test_catalog_prunes_wide_mixed_menu_and_preserves_native_revisions(tmp_path, monkeypatch):
    rates = range(1025, 1041)
    choices = sorted((_dense_rates(q, k) for q, k in product(rates, repeat=2)), key=block_format_key, reverse=True)
    spec = _make_campaign(tmp_path, monkeypatch, tied=True, pure_text=True, mixed=choices, body=DENSE)
    # Rebuild the old, internally consistent v2 catalog with its full 9-bit menu.
    with monkeypatch.context() as patch:
        full = {(DENSE, fmt) for fmt in (*FORMATS, *map(block_format_key, choices))}
        patch.setattr("prismaquant.pact_campaign_package._frontier_pairs", lambda members, curves: full)
        legacy_root = _package(tmp_path, spec, "legacy")
    legacy = _open(legacy_root)
    assert legacy.choice_width == 9
    assert int.from_bytes(b64decode(legacy.table["frontiers"]["a16"][0][2]), "little") >= 256
    legacy_plan = verify_revision_trees(legacy_root)
    with pytest.raises(ValueError, match="block inventory differs from the spec frontiers"):
        verify_revision_trees(legacy_root, spec=tmp_path / "legacy.json")

    root = _package(tmp_path, spec)
    catalog = _open(root)
    plan = verify_revision_trees(root, spec=tmp_path / "hf.json")
    assert catalog.index["tiers"] == legacy.index["tiers"]
    assert plan.keys() == legacy_plan.keys()
    old_pin, new_pin = (codec.sha256(item.index).encode() for item in (legacy, catalog))
    assert new_pin != old_pin
    for revision in plan.keys() - {"catalog"}:
        metadata = {MANIFEST, INDEX, SENSITIVITY} if revision == "main" else {MANIFEST}
        assert plan[revision].keys() == legacy_plan[revision].keys()
        assert all(plan[revision][f] == legacy_plan[revision][f] for f in plan[revision].keys() - metadata)
        manifest = (legacy_root / revision / MANIFEST).read_bytes()
        assert old_pin in manifest
        assert (root / revision / MANIFEST).read_bytes() == manifest.replace(old_pin, new_pin, 1)
    assert catalog.table["loss_scale"] == legacy.table["loss_scale"]
    assert catalog.resident == legacy.resident
    used = set()
    for edition, budgets in legacy.resident.items():
        for budget in budgets:
            choice = legacy.select(budget, edition)
            assert catalog.select(budget, edition) == choice
            used.update(choice.formats)
    wanted = block_format_key(choices[0])
    assert catalog.select(gb_bytes("18"), "a16").formats == (wanted,)
    assert catalog.formats == sorted(used) and catalog.allowed["blackwell"] == used
    assert catalog.mixed_formats == {wanted: min(choices[0].values())}
    assert catalog.choice_width == max(1, (len(used) - 1).bit_length()) < 9
    assert len(legacy.menus[0]) == 259 and len(catalog.menus[0]) == len(used)
    removed = legacy.shards.keys() - catalog.shards.keys()
    assert len(removed) == 259 - len(used)
    recipe = _json(root / "catalog" / SERVING)
    assert removed.isdisjoint(path.name for path in (root / "catalog").iterdir())
    assert removed.isdisjoint(recipe["shards"]) and removed.isdisjoint(plan["catalog"])
    assert removed.isdisjoint(name for names, _ in recipe["resident_backings"] for name in names)
    old_bytes = sum(path.stat().st_size for path in (legacy_root / "catalog").glob("*.safetensors"))
    new_bytes = sum(path.stat().st_size for path in (root / "catalog").glob("*.safetensors"))
    assert old_bytes - new_bytes == sum(legacy.shards[f]["bytes"] for f in removed) > 0

    legacy.table["frontiers"]["a16"][0][2] = encode_choices((511,), 9)
    raw = codec.encoded(legacy.table)
    invalid = CheckpointCatalog(codec.encoded(legacy.index | {"sensitivity_sha256": bytes_sha256hex(raw)}), raw)
    with pytest.raises(ValueError, match="frontier references a missing format"):
        invalid.select(gb_bytes("18"), "a16")


def test_catalog_keeps_formats_used_only_by_lower_editions(tmp_path, monkeypatch):
    prices = _prices

    def block_prices(module, fmt):
        wire, _, loss = prices(module, fmt)
        return wire, 500_000_000, loss if module == BODY else FORMATS.index(fmt)

    monkeypatch.setattr(sys.modules[__name__], "_prices", block_prices)
    root = _package(tmp_path, _make_campaign(tmp_path, monkeypatch))
    catalog = _open(root)
    assert {block: {catalog.formats[row[0]] for row in menu}
            for block, menu in catalog.table["blocks"].items()} == {BODY: {FORMATS[-1]}, HEAD: set(FORMATS)}
    for edition, formats in MENUS.items():
        assert catalog.select(gb_bytes("20"), edition).formats == (formats[0], FORMATS[-1])
    verify_revision_trees(root, spec=tmp_path / "hf.json")


@pytest.mark.parametrize("damage", ["binding", "image", "wire", "unowned"])
def test_catalog_audits_pruned_uniform_exports(tmp_path, monkeypatch, capsys, damage):
    prices = _prices

    def block_prices(module, fmt):
        wire, resident, loss = prices(module, fmt)
        return wire, 500_000_000 if module == BODY else resident, loss

    monkeypatch.setattr(sys.modules[__name__], "_prices", block_prices)
    spec = _make_campaign(tmp_path, monkeypatch, tied=True)
    root = _package(tmp_path, spec)
    catalog = _open(root)
    assert catalog.formats == [FORMATS[-1]] and catalog.choice_width == 1
    assert all(catalog.select(gb_bytes("20"), edition).formats == (FORMATS[-1],) for edition in MENUS)
    verify_revision_trees(root, spec=tmp_path / "hf.json")
    arm = spec["exports"][0]
    ref = arm["binding"]["path"]
    binding = _json(tmp_path / ref)
    if damage == "binding":
        binding["source_files_sha256"] = "0" * 64
        error = "export source differs"
    elif damage == "image":
        binding["image"] = "other.example/image@sha256:" + "0" * 64
        error = "different serving image"
    else:
        path = tmp_path / arm["checkpoint"] / "model.safetensors"
        tensors = load_file(path)
        if damage == "wire":
            tensors[EXPERTS[0] + ".wire"][-1] ^= np.uint8(0x80)
            error = "wire frame differs from priced roles"
        else:
            tensors["extra.input_global_scale"] = np.ones(1, dtype=np.float32)
            error = "unowned wire or scale"
        save_file(tensors, path)
        binding.update(files={path.name: file_sha256hex(path)}, tensors=dict.fromkeys(tensors, path.name))
    arm["binding"] = _replace(tmp_path, ref, binding)
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec, "bad")
    assert error in capsys.readouterr().err and not (tmp_path / "bad").exists()


@pytest.mark.parametrize("rate", [2560, 3072, 3584])
def test_qwen4_text_only_a16_catalog_selects_mlx_rungs(tmp_path, monkeypatch, capsys, rate):
    formats = (*FORMATS[:2], f"{BF}_R{rate}")
    monkeypatch.setattr(sys.modules[__name__], "FORMATS", formats)
    monkeypatch.setattr(sys.modules[__name__], "MENUS", dict(blackwell=formats, fp8=formats[1:], a16=formats[2:]))
    root = _package(tmp_path, _make_campaign(tmp_path, monkeypatch, tied=True))
    catalog = _open(root)
    budget = gb_bytes("24")
    choice = catalog.select(budget, edition="a16", vision=False)
    assert choice.formats == (formats[-1],)
    assert catalog.index["tiers"]["a16-min"]["native_revision"] is None
    assert choice.required_engine_args == ("--language-model-only",)
    capsys.readouterr()
    for platform in ("apple-silicon", "m4"):
        main([str(root), "select", "--vram-budget=24", "--platform", platform])
        assert set(campaign_json(capsys.readouterr().out)["shards"]) == set(choice.shards)
    local = tmp_path / "mlx"
    catalog.materialize(choice, (root / "catalog").joinpath, local, acknowledge_engine_args=True)
    assert _json(local / MANIFEST)["modules"][BODY]["roles"][0]["q256"] == rate
    assert VISION not in _json(local / WEIGHT_INDEX)["weight_map"]


@pytest.mark.parametrize(("block", "family", "rungs", "editions"), [
    (DENSE, FP8, (1088, 1024), ("fp8", "blackwell")),
    (BODY, FP8, (1088, 1088, 1024, 1024, 1024, 1088), ("fp8", "blackwell")),
    (BODY, BF, (1088, 1088, 1024, 1024, 1024, 1088), ("a16", "fp8", "blackwell")),
    (BODY, FP4, (768, 768, 896, 768, 768, 896), ("blackwell",)),
])
def test_mixed_catalog_shares_frames_and_refuses_repinned_bytes(tmp_path, monkeypatch, block, family, rungs, editions):
    units = ([BODY + f".{e}.{p}" for e in range(2) for p in ("gate_proj", "up_proj", "down_proj")] if block == BODY
             else [DENSE.replace("qkv_proj", role) for role in ("q_proj", "k_proj")])
    assignment = {unit: f"{family}_R{q}{T2 if family == FP4 else ''}" for unit, q in zip(units, rungs, strict=True)}
    root = _package(tmp_path, _make_campaign(tmp_path, monkeypatch, tied=True, pure_text=True,
                                            mixed=assignment, body=block))
    opened = _open(root)
    digest = codec.sha256(assignment)
    assert opened.table["mixed_formats"] == {digest: min(assignment.values())}
    shard = f"block-{codec.sha256([block, digest])}.safetensors"
    census = _json(tmp_path / "receipt.json")["resident_inventory"]
    expected_resident = sum(row["byte_count"] for row in census if any(
        owner["operator"] in ("stock/fixed", f"{digest}/{block}") for owner in row["owners"]))
    for edition in editions:
        choice = opened.select(gb_bytes("18"), edition)
        assert choice.formats == (digest,) and choice.loss_ticks == 4
        assert shard in choice.shards and choice.resident_bytes == expected_resident
    for edition in MENUS.keys() - set(editions):
        assert shard not in opened.select(gb_bytes("20"), edition).shards
    revisions = verify_revision_trees(root)
    assert {name for name in revisions["catalog"] if name == shard} == {shard}
    assert set(editions) <= {opened.index["tiers"][name]["edition"] for name, files in revisions.items()
                             if name in opened.index["tiers"] and shard in files}
    catalog = root / "catalog"
    recipe = _json(catalog / SERVING)["shards"][shard]
    group, = recipe["groups"].values()
    scheme = group["scheme"]
    if block == BODY:
        assert scheme["expert_ids"] == ([0, 1] if family == FP4 else [1, 0])
        assert len(scheme["expert_classes"]) == (1 if family == FP4 else 2)
        assert scheme["groups"]["w2"]["q256"] == (896 if family == FP4 else [[1088], [1024]])
    else:
        assert scheme["q256"] == [1088, 1024]
        local = tmp_path / "materialized"
        opened.materialize(choice, catalog.joinpath, local)
        assert _json(local / MANIFEST)["modules"][block]["q256"] == [1088, 1024]
        assert _json(local / WEIGHT_INDEX)["weight_map"][block + ".wire_bytes"] == shard
        alternate = tmp_path / "alternate"
        alternate.mkdir()
        changed = assignment | {units[0]: FP8 + "_R1089"}
        other = _package(alternate, _make_campaign(alternate, monkeypatch, tied=True, pure_text=True,
                                                  mixed=changed, body=block))
        other_choice = _open(other).select(gb_bytes("18"), "fp8")
        assert other_choice.formats == (codec.sha256(changed),) and shard not in other_choice.shards

        table = opened.table | {"frontiers": opened.table["frontiers"] | {"a16": opened.table["frontiers"]["fp8"]}}
        raw = codec.encoded(table)
        invalid = CheckpointCatalog(codec.encoded(opened.index | {"sensitivity_sha256": bytes_sha256hex(raw)}), raw)
        with pytest.raises(ValueError, match="a16 frontier contains an excluded format"):
            invalid.select(gb_bytes("18"), "a16")

    path = catalog / shard
    tensors = load_file(path)
    tensors[recipe["tensors"][0]][-1] ^= np.uint8(0x80)
    path.unlink()
    save_file(tensors, path)
    upload = _json(root / UPLOAD_PLAN)
    files = upload["revisions"]["catalog"]
    files[shard] = dict(bytes=path.stat().st_size, sha256=file_sha256hex(path))
    sensitivity = opened.table
    sensitivity["shards"][shard] = files[shard]
    (catalog / SENSITIVITY).unlink()
    ref = _replace(catalog, SENSITIVITY, sensitivity)
    files[SENSITIVITY] = dict(bytes=ref["byte_count"], sha256=ref["sha256"])
    index = opened.index | {"sensitivity_sha256": ref["sha256"]}
    (catalog / INDEX).unlink()
    ref = _replace(catalog, INDEX, index)
    files[INDEX] = dict(bytes=ref["byte_count"], sha256=ref["sha256"])
    _replace(root, UPLOAD_PLAN, upload)
    with pytest.raises(ValueError, match="wire frame differs from priced roles"):
        verify_revision_trees(root)


@pytest.mark.parametrize(("platform", "family", "rates", "fixed", "error"), [
    ("ampere", FP8, (1088, 1088, 1024), None, "outside menu"),
    ("hopper", FP4, (768, 768, 896), None, "outside menu"),
    ("blackwell", "INT8", (896, 896, 896), None, "outside menu"),
    ("blackwell", "TESSERA_E2M1_K1", (896, 896, 896), None, "outside menu"),
    ("hopper", BF, (1088, 1088, 1024), FORMATS[0], "excludes fixed format"),
    ("ampere", BF, (1088, 1088, 1024), FORMATS[1], "excludes fixed format"),
    ("blackwell", BF, (1088, 1088, 1024), "INT8", "excludes fixed format"),
    ("blackwell", FP4, (768, 768, 896, 896, 896, 768), None, None),
    ("hopper", FP8, (768, 1024, 1024), None, "gate and up"),
    ("hopper", FP8, (768, 768, 1024, 1024, 1024, 768), None, None),
    ("ampere", BF, (1088, 1088, 1024, 1024, 1024, 1088), "PASSTHROUGH", None),
    ("blackwell", FP4, (768, 768, 896, 768, 768, 896), None, None),
    ("blackwell", FP8, (768, 768, 0), None, "mixed family or activation contract"),
])
def test_routed_export_plan_uses_projected_names(tmp_path, platform, family, rates, fixed, error):
    from prismaquant.pact_campaign_plan import export_plan

    native = "model.layers.0.feed_forward.experts" if fixed == "PASSTHROUGH" else BODY
    block = native.replace(".language_model", "")
    projections = ("gate_proj", "up_proj", "down_proj")
    leaves = ("w1", "w3", "w2") if fixed == "PASSTHROUGH" else projections
    units = [f"{block}.{e}.{leaf}" for e in range(len(rates) // 3) for leaf in leaves]
    operator = T2[1:] if family == FP4 else "e4m3_per_row_unfloored_t2" if family == FP8 else "bf16_unquantized"
    grid = {FP4: "E2M1x2", FP8: "E4M3", BF: "BF16"}.get(family, "BF16")
    assignment, entries = {}, {}
    for unit, q in zip(units, rates, strict=True):
        fmt = f"{family}_R{q}" if family not in (FP4, FP8) else f"{family}_R{q}@{operator}"
        if q == 0:
            fmt = FORMATS[2]
        assignment[unit] = fmt
        entries[fmt] = dict(grid=grid, q256=q, activation_contract=operator) if q else dict(grid="BF16", q256=1024)
    topo = _replace(tmp_path, "topo.json", dict(
        blocks=[dict(module=block, members=units, candidate_formats=[(fmt, fmt) for fmt in entries])],
        fixed_wire_manifest={} if fixed is None else {"fixed": fixed}))
    inputs = _replace(tmp_path, "inputs.json", dict(
        topology_sha256=topo["sha256"], passthrough={}, fixed_entries={}, source_keys={}, shared_files={},
        format_entries=entries, stacks={block: dict(source=native, source_layout="out_first_chunked")},
        expert_units={unit: dict(tensor=native + unit.removeprefix(block) + ".weight",
                                 cols=256, expert=i // 3, projection=projections[i % 3])
                      for i, unit in enumerate(units)}))
    spec = dict(topology=topo, plan_inputs=inputs, assignment=_replace(tmp_path, "assignment.json", assignment),
                platform=platform)
    if error:
        with pytest.raises(ValueError, match=error):
            export_plan(spec, tmp_path, tmp_path)
    else:
        export_plan(spec, tmp_path, tmp_path)
        expected = {native + unit.removeprefix(block): q for unit, q in zip(units, rates, strict=True) if q != rates[0]}
        assert _json(tmp_path / "plan.json") == {native: dict(
            grid=grid, q256=rates[0], activation_contract=operator, source_layout="out_first_chunked", unit_q256=expected)}


def test_stage2_requires_one_menu_family_and_contract_per_block():
    mixed = _dense_rates(1088, 1024, FP8)
    units = list(mixed)
    menu = [*mixed.values(), FORMATS[2], "D_R832"]
    block = dict(module=DENSE, members=units, candidate_formats=[(fmt, fmt) for fmt in menu])
    for fmt in menu:
        assert require_placement([block], {}, "uniform", dict.fromkeys(units, fmt), "arm") == (
            "uniform", {fmt.split("_R")[0]: 1})
    assert require_placement([block], {}, "uniform", mixed, "arm") == ("uniform", {FP8: 1})
    for formats in (mixed | {units[1]: FORMATS[2]}, dict.fromkeys(units, BF + "_R3072")):
        with pytest.raises(ValueError, match="assignment outside"):
            require_placement([block], {}, "uniform", formats, "arm")


@pytest.mark.parametrize(("case", "reason"), [
    ("valid", None),
    ("config-epsilon", "export changed the source configuration"),
    ("config-target", "config targets differ from the producer module roster"),
    ("ignored-target", "both declared and ignored"),
    ("unfinished-part", "unfinished export_partition"),
    ("fixed-family", "fixed frames differ from the uniform bootstrap family"),
    ("wrong-menu", "assignment outside"),
    ("mixed-roles", "fixed frames differ from the uniform bootstrap family"),
    ("absent-placement", "missing Stage 2 placement"),
])
def test_stage2_measurement_validates_placement_before_vllm(tmp_path, monkeypatch, case, reason):
    from importlib import metadata
    from types import SimpleNamespace
    from prismaquant.pact_campaign_plan import deployed
    from tools import pact_runtime_measure as runtime

    spec = _make_campaign(tmp_path, monkeypatch, fixed_head=True, body=DENSE, mixed=_dense_rates(1088, 1024, FP8))
    arm = spec["exports"][{"fixed-family": 1, "mixed-roles": -1}.get(case, 2)]
    topology = _json(tmp_path / "topology.json")
    if case == "wrong-menu":
        topology["blocks"][0]["candidate_formats"] = [(FORMATS[1], FORMATS[1])]
    topo_ref = _replace(tmp_path, "measure-topology.json", topology)
    plan = _json(tmp_path / "plan.json") | dict(shared_files={}, topology_sha256=topo_ref["sha256"])
    plan_ref = _replace(tmp_path, "measure-plan.json", plan)
    binding = _json(tmp_path / arm["binding"]["path"]) | dict(index_sha256=None, plan_inputs_sha256=plan_ref["sha256"])
    checkpoint = tmp_path / arm["checkpoint"]
    manifest = _json(checkpoint / MANIFEST)
    _, assignment = deployed(plan, topology, manifest)
    if case == "unfinished-part":
        manifest["export_partition"] = dict(schema="tessera.serving-part.v1", index=0, count=2)
        binding["manifest_sha256"] = _replace(checkpoint, MANIFEST, manifest)["sha256"]
    if case in {"config-epsilon", "config-target", "ignored-target"}:
        config = _json(checkpoint / CONFIG)
        if case == "config-epsilon":
            config["text_config"]["rms_norm_eps"] = 1.0
        elif case == "config-target":
            groups = config["quantization_config"]["config_groups"]
            next(row for row in groups.values() if row["targets"] == [HEAD])["targets"] = ["lm_head"]
        else:
            config["quantization_config"]["ignore"] = [HEAD]
        binding["config_sha256"] = _replace(checkpoint, CONFIG, config)["sha256"]
    request = dict(topology=topo_ref, plan_inputs=plan_ref, checkpoint=str(checkpoint), image=QWEN4_IMAGE,
                   assignment=_replace(tmp_path, "assignment.json", assignment),
                   export_binding=_replace(tmp_path, "measure-binding.json", binding),
                   manifest_sha256=binding["manifest_sha256"], source_files={"sha256": binding["source_files_sha256"]})
    if case != "absent-placement":
        request["placement"] = {"layout": "uniform"}

    class ReachedConstructor(Exception):
        pass

    def construct(**options):
        assert options["model"] == str(checkpoint)
        raise ReachedConstructor

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=construct, SamplingParams=object))
    version = metadata.version
    monkeypatch.setattr(metadata, "version", lambda name: "test" if name == "vllm" else version(name))
    monkeypatch.setattr(runtime, "require_spark_host", lambda: None)
    monkeypatch.setattr(runtime, "serving_identity", lambda *_: ({}, None, b""))
    monkeypatch.setattr("prismaquant.pact_campaign_io.readonly_files", lambda *_: None)
    monkeypatch.setattr(runtime, "readonly_files", lambda *_: None)
    with pytest.raises(ValueError, match=reason) if reason else pytest.raises(ReachedConstructor):
        runtime.measure_arm("stage2", request, tmp_path, tmp_path)


def test_dense_export_plan_writes_each_tensor_rate(tmp_path):
    from prismaquant.pact_campaign_plan import export_plan

    formats = _dense_rates(1088, 1024)
    high, low = formats.values()
    units = list(formats)
    tensors = {unit: unit + ".weight" for unit in units}
    block = dict(module=DENSE, members=units, candidate_formats=[(fmt, fmt) for fmt in (high, low, FORMATS[1])])
    topology_doc = dict(blocks=[block])
    topology = _replace(tmp_path, "topology.json", topology_doc)
    inputs = _replace(tmp_path, "inputs.json", dict(
        topology_sha256=topology["sha256"], passthrough={}, fixed_entries={}, stacks={}, source_keys=tensors,
        shared_files={}, format_entries={high: dict(grid="BF16", q256=1088), low: dict(grid="BF16", q256=1024)}))
    assignment = _replace(tmp_path, "assignment.json", formats)
    export_plan(dict(topology=topology, plan_inputs=inputs, assignment=assignment, platform="ampere"), tmp_path, tmp_path)
    assert _json(tmp_path / "plan.json") == {
        tensors[unit]: dict(grid="BF16", q256=q, activation_contract="bf16_unquantized")
        for unit, q in zip(units, (1088, 1024), strict=True)}


@pytest.mark.parametrize("wrong_entry", ["format_entries", "fixed_entries"])
def test_export_plan_rejects_grid_outside_uniform_or_fixed_tier(tmp_path, wrong_entry):
    from prismaquant.pact_campaign_plan import export_plan

    fmt = FORMATS[2]
    variable, fixed = "model.layers.0.q_proj", "model.layers.0.o_proj"
    topology = _replace(tmp_path, "topology.json", dict(
        blocks=[dict(module=variable, members=[variable], candidate_formats=[(fmt, fmt)])],
        fixed_wire_manifest={fixed: fmt}))
    source = {name: f"{name}.weight" for name in (variable, fixed)}
    good = dict(grid="BF16", q256=1024)
    inputs = dict(topology_sha256=topology["sha256"], passthrough={}, fixed_members={fixed: [fixed]},
                  fixed_entries={source[fixed]: good}, format_entries={fmt: good}, stacks={}, source_keys=source,
                  shared_files={})
    spec = dict(topology=topology, assignment=_replace(tmp_path, "assignment.json", {variable: fmt}), platform="ampere")
    export_plan(spec | {"plan_inputs": _replace(tmp_path, "inputs.json", inputs)}, tmp_path, tmp_path)
    assert _json(tmp_path / "plan.json") == dict.fromkeys(source.values(), good)
    inputs[wrong_entry] = dict.fromkeys(inputs[wrong_entry], good | {"grid": "E4M3"})
    with pytest.raises(ValueError, match="plan entry differs from the assigned format"):
        export_plan(spec | {"plan_inputs": _replace(tmp_path, "inputs.json", inputs)}, tmp_path, tmp_path)


@pytest.mark.parametrize("tamper", ["resident", "truncate", "census"])
def test_catalog_replays_frontier_and_reconstructs_census(tmp_path, monkeypatch, tamper):
    spec = _make_campaign(tmp_path, monkeypatch)
    refs = spec["variants"]["blackwell"]
    priced, schedule, frontier, _ = catalog_frontier(tmp_path, refs)
    assert "allowed_formats" not in priced
    assert schedule["fixed_resident"] == [gb_bytes("17")]
    for edition in ("a16", "fp8"):
        variant, _, _, _ = catalog_frontier(tmp_path, spec["variants"][edition])
        assert set(variant["allowed_formats"]) == set(MENUS[edition])
    summary_path = tmp_path / refs["summary"]["path"]
    report = _json(summary_path)
    track = report["tracks"]["blackwell"]
    assert track["allowed_formats"] is None
    case = track["cases"]["full"]
    if tamper == "census":
        priced["stock"] = []
        refs["prices"] = _replace(tmp_path, refs["prices"]["path"], priced)
        report["prices_sha256"] = refs["prices"]["sha256"]
    else:
        point = frontier["points"][0]
        if tamper == "truncate":
            frontier["points"].remove(point)
            del case["points"][point["point_id"]]
        else:
            point["resident_by_rank"] = [1]
        case["frontier"] = _replace(summary_path.parent, case["frontier"]["path"], frontier)
        for row in frontier["points"]:
            ref = case["points"][row["point_id"]]
            proof = _json(summary_path.parent / ref["path"])
            proof["frontier_sha256"] = case["frontier"]["sha256"]
            proof["resident_by_rank"] = row["resident_by_rank"]
            case["points"][row["point_id"]] = _replace(summary_path.parent, ref["path"], proof)
    refs["summary"] = _replace(tmp_path, refs["summary"]["path"], report)
    error = "fixed frame owners differ" if tamper == "census" else "frontier replay differs|wire or resident proof differs"
    with pytest.raises(ValueError, match=error):
        catalog_frontier(tmp_path, refs)


def test_optimum_cases_package_one_exact_point_for_each_cap(packaged, capsys):
    root = packaged(optimum=True)
    work = root.parent
    main([str(root), "verify", "--spec", str(work / "hf.json")])
    assert "Verified" in capsys.readouterr().out
    solved = _json(work / "blackwell/report/stage3_frontier_summary.json")["tracks"]["blackwell"]["cases"]
    assert {name: (case["goal"], case["status"], len(case["points"])) for name, case in solved.items()} == {
        name: ("optimum", "infeasible" if name == "none" else "complete", name != "none") for name in OPTIMUM["blackwell"]}
    catalog = _open(root)
    rows = catalog.table["frontiers"]
    assert {edition: [row[:2] for row in curve] for edition, curve in rows.items()} == dict(
        blackwell=[[gb_bytes("18"), 38], [gb_bytes("18.8"), 16], [gb_bytes("20.7"), 0]],
        fp8=[[gb_bytes("18.8"), 16], [gb_bytes("20.7"), 0]], a16=[[gb_bytes("20.7"), 0]])
    # The frontier catalog of the same campaign is the oracle: each case row is one of its rows, choices included.
    exact = _open(packaged())
    assert all(row in exact.table["frontiers"][edition] for edition, curve in rows.items() for row in curve)
    assert len(exact.table["frontiers"]["blackwell"]) == 5
    for edition, caps in dict(blackwell=("18", "19", "21"), fp8=("18.8", "21"), a16=("21",)).items():
        for cap in map(gb_bytes, caps):
            feasible = [(body[2] + head[2], gb_bytes("17") + body[1] + head[1])
                        for body, head in product(*([_prices(module, fmt) for fmt in MENUS[edition]] for module in (BODY, HEAD)))
                        if gb_bytes("17") + body[1] + head[1] <= cap]
            picked = catalog.select(cap, edition)
            assert (picked.loss_ticks, picked.resident_bytes) == min(feasible)
    # No case has a cap between 19 GB and the maximum. The exact frontier has loss 8 at 19.5 GB.
    assert catalog.select(gb_bytes("19.6"), "blackwell").loss_ticks == 16
    # The point of the 19 GB cap has 18.8 GB, so a budget below that cap can get it.
    assert catalog.select(gb_bytes("18.9"), "blackwell").loss_ticks == 16
    assert exact.select(gb_bytes("19.6"), "blackwell").loss_ticks == 8
    with pytest.raises(ValueError, match="blackwell requires at least 18000000000 resident bytes"):
        catalog.select(gb_bytes("18") - 1, "blackwell")
    grid = tier_grid(catalog, "blackwell", epsilon=0)
    assert [(grid[name][0].resident_bytes, grid[name][0].loss_ticks) for name in ("min", "max")] == [
        (gb_bytes("18"), 38), (gb_bytes("20.7"), 0)]
    lone = tier_grid(catalog, "a16")
    assert "max" not in lone and lone["min"][0].resident_bytes == gb_bytes("20.7")
    assert catalog.index["tiers"]["blackwell-min"]["resident_bytes"] == gb_bytes("18")


@pytest.mark.parametrize("optimum, change, error", [
    (True, dict(cases=["max", "mid"]), "must reach the minimum resident bytes"),
    (True, dict(cases=["mid", "min"]), "must reach the minimum loss at its smallest resident bytes"),
    *((True, dict(cases=["max", "min", cap]), "only a resident cap") for cap in ("wire", "placement", "latency")),
    (True, dict(cases=["max", "min", "none"]), "complete optimum solves with one point"),
    (True, dict(cases=["max", "min", "max"]), "unique names"),
    (True, dict(cases=[]), "non-empty list"),
    (True, dict(case="max"), "either case or cases"),
    (True, dict(cases=None), "either case or cases"),
    (True, dict(cases=None, case="max"), "complete, unconstrained Stage 3 frontier"),
    (False, dict(case=None, cases=["full"]), "complete optimum solves with one point"),
])
def test_catalog_refuses_cases_without_exact_optimum_endpoints(packaged, optimum, change, error):
    work = packaged(optimum=optimum).parent
    refs = _json(work / "hf.json")["variants"]["blackwell"] | change
    with pytest.raises(ValueError, match=error):
        catalog_frontier(work, {key: value for key, value in refs.items() if value is not None})


def test_optimum_cases_need_the_smallest_point_of_the_minimum_loss(tmp_path, monkeypatch):
    refs = _make_campaign(tmp_path, monkeypatch, optimum="tie")["variants"]["blackwell"]
    solved = _json(tmp_path / refs["summary"]["path"])["tracks"]["blackwell"]["cases"]
    # The uncapped solve takes the loss tie on wire bytes. It is 1.2 GB above the cap that gives the same loss.
    assert {name: [(p["total_resident_bytes"], p["loss_ticks"]) for p in solved[name]["pareto_curve"]]
            for name in ("max", "sat")} == dict(max=[(gb_bytes("20.7"), 0)], sat=[(gb_bytes("19.5"), 0)])
    with pytest.raises(ValueError, match="must reach the minimum loss at its smallest resident bytes"):
        catalog_frontier(tmp_path, refs | {"cases": ["max", "min"]})
    frontier = catalog_frontier(tmp_path, refs | {"cases": ["sat", "min"]})[2]
    assert [(p["resident_by_rank"], p["loss"]) for p in frontier["points"]] == [
        ([gb_bytes("18")], 38), ([gb_bytes("19.5")], 0)]


def test_verify_refuses_a_catalog_from_other_cases_than_the_spec(packaged):
    root = packaged(optimum=True)
    work = root.parent
    spec = _json(work / "hf.json")
    spec["variants"]["blackwell"]["cases"] = ["max", "min"]
    sparse = _package(work, spec, "sparse")
    verify_revision_trees(sparse, spec=work / "sparse.json")
    assert [row[:2] for row in _open(sparse).table["frontiers"]["blackwell"]] == [[gb_bytes("18"), 38], [gb_bytes("20.7"), 0]]
    for catalog, other in ((sparse, "hf.json"), (root, "sparse.json")):
        with pytest.raises(ValueError, match="blackwell frontier differs from the spec"):
            verify_revision_trees(catalog, spec=work / other)


def test_optimum_curve_requires_complete_cases_and_block_local_backings(packaged):
    from prismaquant.pact_campaign_report import _optimum_curve

    work = packaged(optimum=True).parent
    solved = [_json(work / "blackwell" / name / "frontier.json") for name in ("max", "min")]
    schedule, receipt = _json(work / "blackwell/schedule.json"), _json(work / "receipt.json")
    curve = _optimum_curve(solved, schedule, receipt, {BODY, HEAD})
    assert [point["resident_by_rank"] for point in curve["points"]] == [[gb_bytes("18")], [gb_bytes("20.7")]]
    for change, error in (({"complete": False}, "complete optimum solves with one point"), ({"loss_scale": 2}, "different loss scales")):
        with pytest.raises(ValueError, match=error):
            _optimum_curve([solved[0] | change, solved[1]], schedule, receipt, {BODY, HEAD})
    fixed = next(row for row in receipt["resident_inventory"] if row["backing"] == "fixed")
    fixed["owners"].append(fixed["owners"][0] | {"module": "model.language_model.norm"})
    assert _optimum_curve(solved, schedule, receipt, {BODY, HEAD}) == curve
    fixed["owners"].append(fixed["owners"][0] | {"module": BODY})
    with pytest.raises(ValueError, match="each resident backing in one block"):
        _optimum_curve(solved, schedule, receipt, {BODY, HEAD})


def test_grid_clips_card_aliases_and_keeps_saturation(packaged):
    root = packaged()
    catalog = _open(root)
    grid = tier_grid(catalog, "blackwell", epsilon=100)
    assert set(name for name, (_, card) in grid.items() if card is None) == {"min", "max"}
    assert grid["min"][0].loss_ticks > grid["max"][0].loss_ticks == 0
    assert grid["24gb-max"][1] == gb_bytes("24")
    assert "12gb-balanced" not in grid
    assert "blackwell-max-vl" in catalog.index["tiers"]
    assert not any("20.70000001" in name for name in catalog.index["tiers"])
    index = (root / "catalog" / INDEX).read_bytes()
    data = (root / "catalog" / SENSITIVITY).read_bytes()
    with pytest.raises(ValueError, match="SHA-256"):
        CheckpointCatalog(index, data + b" ")


@pytest.mark.parametrize("collision", ["ignored", "declared"])
def test_qwen4_targets_must_be_distinct_after_mapping(collision):
    from prismaquant.pact_campaign_roles import validate_serving_targets

    producer = "model.language_model.layers.0.self_attn.qkv_proj"
    runtime = "language_model.model.layers.0.self_attn.qkv_proj"
    targets = [producer, runtime] if collision == "declared" else [producer]
    config = dict(config_groups={name: {"targets": [name]} for name in targets},
                  ignore=[runtime] if collision == "ignored" else [])
    reason = "same runtime module" if collision == "declared" else "both declared and ignored"
    with pytest.raises(ValueError, match=reason):
        validate_serving_targets(config, dict.fromkeys(targets), architectures=["Qwen4MoeForConditionalGeneration"])


def test_qwen4_package_and_verify_refuse_mapped_ignore(tmp_path, monkeypatch, capsys):
    plan, block, mixed = _qwen_plan(tmp_path)
    spec = _make_campaign(tmp_path, monkeypatch, planned=plan, body=block, mixed=mixed)
    root = _package(tmp_path, spec, "valid")
    runtime = plan["runtime_modules"][block]
    recipe = _json(root / "catalog" / SERVING)
    recipe["quantization"]["ignore"] = [runtime]
    _repin_catalog_recipe(root, recipe)
    with pytest.raises(ValueError, match="both declared and ignored"):
        verify_revision_trees(root, spec=tmp_path / "valid.json")

    for arm in spec["exports"]:
        checkpoint = tmp_path / arm["checkpoint"]
        config = _json(checkpoint / CONFIG)
        config["quantization_config"]["ignore"] = [runtime]
        binding = _json(tmp_path / arm["binding"]["path"])
        binding["config_sha256"] = _replace(checkpoint, CONFIG, config)["sha256"]
        arm["binding"] = _replace(tmp_path, arm["binding"]["path"], binding)
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec)
    assert "both declared and ignored" in capsys.readouterr().err
    assert not (tmp_path / "hf").exists()


@pytest.mark.parametrize("legacy_export_serving", [False, True])
def test_censused_head_owner_legacy_serving_fallback_and_mounted_contract(monkeypatch, legacy_export_serving):
    import tessera.export_serving as export_serving
    from prismaquant.pact_campaign_roles import _cached_head_owner

    if legacy_export_serving:
        monkeypatch.delattr(export_serving, "mapped_head_owner", raising=False)
        monkeypatch.delattr(export_serving, "offered_head_owners", raising=False)
    _cached_head_owner.cache_clear()
    try:
        assert censused_head_owner(("Qwen4MoeForConditionalGeneration",), "lm_head.weight") == "language_model.lm_head"

        mounted = {
            "construction": {
                "architectures": [
                    {
                        "architecture": "SyntheticMountedHeadForCausalLM",
                        "hf_to_vllm_mapper_unstacked": {
                            "orig_to_new_prefix": {"lm_head.": "language_model.lm_head."},
                            "orig_to_new_substr": {},
                            "orig_to_new_suffix": {},
                        },
                        "offered_non_linear": [
                            {"prefix_pattern": "language_model.lm_head", "class": "ParallelLMHead"},
                            {"prefix_pattern": "language_model.model.layers.*.mlp.experts", "class": "RoutedExperts"},
                        ],
                    },
                    {
                        "architecture": "SyntheticMissingHeadForCausalLM",
                        "hf_to_vllm_mapper_unstacked": {
                            "orig_to_new_prefix": {},
                            "orig_to_new_substr": {},
                            "orig_to_new_suffix": {},
                        },
                        "offered_non_linear": [
                            {"prefix_pattern": "language_model.lm_head", "class": "RoutedExperts"},
                        ],
                    },
                    {
                        "architecture": "SyntheticDroppedHeadForCausalLM",
                        "hf_to_vllm_mapper_unstacked": {
                            "orig_to_new_prefix": {"lm_head.": None},
                            "orig_to_new_substr": {},
                            "orig_to_new_suffix": {},
                        },
                        "offered_non_linear": [
                            {"prefix_pattern": "language_model.lm_head", "class": "ParallelLMHead"},
                        ],
                    },
                ],
            },
        }

        assert censused_head_owner(
            ("SyntheticMountedHeadForCausalLM",), "lm_head.weight", contract=mounted,
        ) == "language_model.lm_head"
        with pytest.raises(ValueError, match="no offered ParallelLMHead"):
            censused_head_owner(("Qwen4MoeForConditionalGeneration",), "lm_head.weight", contract={})
        with pytest.raises(ValueError, match="no offered ParallelLMHead"):
            censused_head_owner(("SyntheticMissingHeadForCausalLM",), "lm_head.weight", contract=mounted)
        with pytest.raises(ValueError, match="construction census lacks an output head"):
            censused_head_owner(("SyntheticMountedHeadForCausalLM",), "output.weight", contract=mounted)
        with pytest.raises(ValueError, match="DROPS"):
            censused_head_owner(("SyntheticDroppedHeadForCausalLM",), "lm_head.weight", contract=mounted)
    finally:
        _cached_head_owner.cache_clear()


@pytest.mark.parametrize("collision", ["ignored", "declared"])
def test_validate_serving_targets_uses_mounted_contract(collision, monkeypatch):
    import tessera.serving.contract as tessera_contract
    from prismaquant.pact_campaign_roles import validate_serving_targets

    def refuse():
        raise AssertionError("a mounted contract must not read the packaged contract")

    monkeypatch.setattr(tessera_contract, "load_serving_contract", refuse)
    monkeypatch.setattr(tessera_contract, "contract_path", refuse)

    mounted = {
        "construction": {
            "architectures": [
                {
                    "architecture": "SyntheticMountedTargetsForCausalLM",
                    "hf_to_vllm_mapper_unstacked": {
                        "orig_to_new_prefix": {"model.custom.": "runtime.custom."},
                        "orig_to_new_substr": {},
                        "orig_to_new_suffix": {},
                    },
                    "offered_non_linear": [],
                },
            ],
        },
    }
    producer = "model.custom.layers.0.proj"
    runtime = "runtime.custom.layers.0.proj"
    targets = [producer, runtime] if collision == "declared" else [producer]
    config = dict(
        config_groups={name: {"targets": [name]} for name in targets},
        ignore=[runtime] if collision == "ignored" else [],
    )
    reason = "same runtime module" if collision == "declared" else "both declared and ignored"
    with pytest.raises(ValueError, match=reason):
        validate_serving_targets(
            config, dict.fromkeys(targets),
            architectures=["SyntheticMountedTargetsForCausalLM"], contract=mounted,
        )


def _targets_config(targets, ignore=()):
    return dict(config_groups={name: {"targets": [name]} for name in targets}, ignore=list(ignore))


@pytest.mark.parametrize("collision", ["ignored", "declared"])
def test_validate_serving_targets_ignores_edits_to_tessera_cached_contract(collision):
    from tessera.serving.contract import cached_serving_contract, construction_entry, vllm_module_name
    from prismaquant.pact_campaign_roles import validate_serving_targets

    architectures = ["Qwen4MoeForConditionalGeneration"]
    producer = "model.language_model.layers.0.self_attn.qkv_proj"
    runtime = "language_model.model.layers.0.self_attn.qkv_proj"
    targets = [producer, runtime] if collision == "declared" else [producer]
    config = _targets_config(targets, [runtime] if collision == "ignored" else [])
    reason = "same runtime module" if collision == "declared" else "both declared and ignored"
    with pytest.raises(ValueError, match=reason):
        validate_serving_targets(config, dict.fromkeys(targets), architectures=architectures)
    shared = construction_entry(architectures, cached_serving_contract())
    table = shared["hf_to_vllm_mapper_unstacked"]
    saved = {field: dict(rules) for field, rules in table.items()}
    try:
        for rules in table.values():
            rules.clear()
        assert vllm_module_name(shared, producer) == producer
        with pytest.raises(ValueError, match=reason):
            validate_serving_targets(config, dict.fromkeys(targets), architectures=architectures)
    finally:
        for field, rules in saved.items():
            table[field].update(rules)


def test_validate_serving_targets_reloads_a_replaced_packaged_contract(tmp_path, monkeypatch):
    import json
    import tessera.serving.contract as tessera_contract
    from prismaquant.pact_campaign_roles import _serving_contract_mapper, validate_serving_targets

    def write_contract(prefix):
        mapper = dict(orig_to_new_prefix={"model.custom.": prefix}, orig_to_new_substr={}, orig_to_new_suffix={})
        path.write_text(json.dumps({"construction": {"architectures": [dict(
            architecture="SyntheticPackagedForCausalLM", hf_to_vllm_mapper_unstacked=mapper,
            offered_non_linear=[])]}}))

    def check(runtime, collides):
        targets = ["model.custom.layers.0.proj", runtime]
        call = lambda: validate_serving_targets(_targets_config(targets), dict.fromkeys(targets),
                                                architectures=["SyntheticPackagedForCausalLM"])
        if collides:
            with pytest.raises(ValueError, match="same runtime module"):
                call()
        else:
            call()

    path = tmp_path / "runtime_contract.json"
    loads = []
    monkeypatch.setattr(tessera_contract, "contract_path", lambda: path)
    monkeypatch.setattr(tessera_contract, "load_serving_contract",
                        lambda: loads.append(path.read_text()) or json.loads(loads[-1]))
    write_contract("runtime.custom.")
    check("runtime.custom.layers.0.proj", collides=True)
    check("runtime.custom.layers.0.proj", collides=True)
    assert len(loads) == 1
    entry, _ = _serving_contract_mapper(["SyntheticPackagedForCausalLM"], None)
    with pytest.raises(TypeError):
        entry["hf_to_vllm_mapper_unstacked"]["orig_to_new_prefix"]["model.custom."] = "other.custom."
    write_contract("replaced.custom.")
    check("runtime.custom.layers.0.proj", collides=False)
    check("replaced.custom.layers.0.proj", collides=True)
    assert len(loads) == 2
    monkeypatch.setattr(tessera_contract, "load_serving_contract", lambda: {"construction": {}})
    check("replaced.custom.layers.0.proj", collides=False)


def test_stage2_measure_arm_threads_mounted_contract_without_export_serving_head_helpers(tmp_path, monkeypatch):
    from importlib import metadata
    from types import SimpleNamespace
    import tessera.export_serving as export_serving
    from prismaquant.pact_campaign_plan import deployed
    from prismaquant.pact_campaign_roles import _cached_head_owner
    from tools import pact_runtime_measure as runtime

    plan, block, mixed = _qwen_plan(tmp_path, fixed_head=True)
    spec = _make_campaign(tmp_path, monkeypatch, planned=plan, body=block, mixed=mixed, fixed_head=True)
    arm = spec["exports"][2]
    topology = _json(tmp_path / "topology.json")
    topo_ref = _replace(tmp_path, "measure-topology.json", topology)
    plan_doc = _json(tmp_path / "plan.json") | dict(shared_files={}, topology_sha256=topo_ref["sha256"])
    plan_ref = _replace(tmp_path, "measure-plan.json", plan_doc)
    binding = _json(tmp_path / arm["binding"]["path"]) | dict(index_sha256=None, plan_inputs_sha256=plan_ref["sha256"])
    checkpoint = tmp_path / arm["checkpoint"]
    manifest = _json(checkpoint / MANIFEST)
    _, assignment = deployed(plan_doc, topology, manifest)
    request = dict(
        topology=topo_ref, plan_inputs=plan_ref, checkpoint=str(checkpoint), image=QWEN4_IMAGE,
        assignment=_replace(tmp_path, "assignment.json", assignment),
        export_binding=_replace(tmp_path, "measure-binding.json", binding),
        manifest_sha256=binding["manifest_sha256"],
        source_files={"sha256": binding["source_files_sha256"]},
        placement={"layout": "uniform"},
    )
    mounted_contract = export_serving.load_serving_contract()

    class ReachedConstructor(Exception):
        pass

    def construct(**options):
        assert options["model"] == str(checkpoint)
        raise ReachedConstructor

    monkeypatch.delattr(export_serving, "mapped_head_owner", raising=False)
    monkeypatch.delattr(export_serving, "offered_head_owners", raising=False)
    _cached_head_owner.cache_clear()
    try:
        monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=construct, SamplingParams=object))
        version = metadata.version
        monkeypatch.setattr(metadata, "version", lambda name: "test" if name == "vllm" else version(name))
        monkeypatch.setattr(runtime, "require_spark_host", lambda: None)
        monkeypatch.setattr("prismaquant.pact_campaign_io.readonly_files", lambda *_: None)
        monkeypatch.setattr(runtime, "readonly_files", lambda *_: None)

        monkeypatch.setattr(runtime, "serving_identity", lambda *_: ({}, mounted_contract, b""))
        with pytest.raises(ReachedConstructor):
            runtime.measure_arm("stage2", request, tmp_path, tmp_path)

        monkeypatch.setattr(runtime, "serving_identity", lambda *_: ({}, {}, b""))
        with pytest.raises(ValueError, match="no offered ParallelLMHead"):
            runtime.measure_arm("stage2", request, tmp_path, tmp_path)
    finally:
        _cached_head_owner.cache_clear()


def test_qwen4_mtp_shared_vocab_and_ast_probes(tmp_path, monkeypatch):
    from prismaquant.pact_campaign_roles import (
        _parse_embedding_cached_export_source,
        _parse_qwen4_mtp_vocab_source, _parse_qwen4_mtp_wires_source, _parse_selective_embedding_owners_source,
        _selective_embedding_owners, censused_embedding_owner, qwen4_mtp_shares_vocab,
        tessera_supports_embedding_cached_export, tessera_supports_mtp_export,
        tessera_supports_qwen4_mtp_shared_vocab, tessera_supports_qwen4_mtp_wires,
    )
    from prismaquant.pact_checkpoint_catalog import mtp_head_error

    # Exercise all 4 real AST source parsers on negative (pre-feature) and positive (post-feature) source snippets.
    assert not _parse_qwen4_mtp_vocab_source("x = 1")
    assert _parse_qwen4_mtp_vocab_source("_QWEN4_DRAFT_ARCHITECTURE = 'Qwen4ExpMTP'\nclass _Qwen4DraftLoad: pass\n")
    assert not _parse_qwen4_mtp_wires_source("def _qwen4_mtp_lookup(self, p): return None\n")
    assert _parse_qwen4_mtp_wires_source(
        "def _qwen4_mtp_lookup(self, p): return [('wire', self.target_scheme), ('ignore', self.ignore)]\n")
    assert _parse_selective_embedding_owners_source("EMBEDDING_WEIGHT = 'model.embed_tokens.weight'\n") == {}
    assert _parse_selective_embedding_owners_source(
        "SELECTIVE_EMBEDDING_OWNERS = {'Qwen4MoeForConditionalGeneration': 'language_model.model.embed_tokens'}\n"
    ) == {"Qwen4MoeForConditionalGeneration": "language_model.model.embed_tokens"}
    old_exp = "def _m(): raise SystemExit('embedding_gather does not support --partition, --cached-units')\n"
    new_exp = ("def _m():\n"
               "    a = 'tied_vocab does not support --partition, --cached-units'\n"
               "    b = 'embedding_gather does not support --require-lane'\n")
    new_parts = "def merge_serving_parts(): return 'embedding_gather'\n"
    assert not _parse_embedding_cached_export_source(old_exp, new_parts)
    assert not _parse_embedding_cached_export_source(new_exp, "def merge_serving_parts(): return None\n")
    assert _parse_embedding_cached_export_source(new_exp, new_parts)
    # Contract v86 pin d4cc54645 ships all #6015 capabilities live (T#2753, T#2755, T#2765, T#2770).
    assert tessera_supports_qwen4_mtp_shared_vocab()
    assert tessera_supports_qwen4_mtp_wires()
    assert tessera_supports_embedding_cached_export()
    assert tessera_supports_mtp_export(("Qwen4MoeForConditionalGeneration",))
    assert _selective_embedding_owners() == {"Qwen4MoeForConditionalGeneration": "language_model.model.embed_tokens"}
    unselected_contract = {"construction": {"architectures": [{"architecture": "Qwen3ForCausalLM", "offered": [], "never_offered": [],
        "disagreements": [], "selected_targets": ["lm_head"],
        "offered_non_linear": [{"class": "VocabParallelEmbedding", "prefix_pattern": "model.embed_tokens"}]}]}}
    with pytest.raises(ValueError, match="no admitted VocabParallelEmbedding"):
        censused_embedding_owner(("Qwen3ForCausalLM",), "model.embed_tokens.weight", contract=unselected_contract)

    qwen_cfg = dict(architectures=["Qwen4MoeForConditionalGeneration"],
                    text_config=dict(tie_word_embeddings=False, mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False))
    tessera_head = {"lm_head.wire_bytes", "model.language_model.embed_tokens.weight"}
    monkeypatch.setattr("prismaquant.pact_campaign_roles._tessera_qwen4_mtp_vocab_capable", lambda: False)
    assert not qwen4_mtp_shares_vocab(qwen_cfg) and mtp_head_error(qwen_cfg, tessera_head) == MTP_HEAD_ERROR
    monkeypatch.setattr("prismaquant.pact_campaign_roles._tessera_qwen4_mtp_vocab_capable", lambda: True)
    assert qwen4_mtp_shares_vocab(qwen_cfg) and mtp_head_error(qwen_cfg, tessera_head) is None
    assert mtp_head_error(qwen_cfg, {"lm_head.wire_bytes", "model.language_model.embed_tokens.wire_bytes"}) is None
    # Root tie_word_embeddings=True wins over text_config=False (matching Tessera), dedicated/dual/missing refused.
    assert not qwen4_mtp_shares_vocab(qwen_cfg | {"tie_word_embeddings": True})
    assert mtp_head_error(qwen_cfg, tessera_head | {"mtp.embed_tokens.weight"}) is not None
    assert mtp_head_error(qwen_cfg, tessera_head | {"lm_head.weight"}) is not None
    assert mtp_head_error(qwen_cfg, {"lm_head.wire_bytes"}) is not None
    assert not qwen4_mtp_shares_vocab(dict(qwen_cfg, text_config=qwen_cfg["text_config"] | {"mtp_use_dedicated_embeddings": True}))
    assert not qwen4_mtp_shares_vocab(dict(architectures=["Qwen3ForCausalLM"], tie_word_embeddings=False))

    spec = _make_campaign(tmp_path, monkeypatch, fixed_head=True, mtp_residency=True)
    root = _package(tmp_path, spec)
    verify_revision_trees(root)
    opened, serving = _open(root), _json(root / "catalog" / SERVING)
    assert opened.components["mtp"]["refusal"] is None and opened.components["mtp"]["shared_vocab"] is True
    assert serving["mtp_duplicate_bytes"] == 0
    choice = opened.select(gb_bytes("22"), "blackwell", vision=True, mtp=True)
    assert any(s.startswith("lm-head-tessera_") for s in choice.shards) and "mtp-00001.safetensors" in choice.shards
    assert opened._checkpoint_documents(choice, serving)[MANIFEST]["totals"]["per_rank"]["ranks"][0]["items"]["mtp_draft_embed_head_duplicate_bytes"] == 0
    monkeypatch.setattr("prismaquant.pact_campaign_roles._tessera_qwen4_mtp_vocab_capable", lambda: False)
    with pytest.raises(ValueError, match=re.escape(MTP_HEAD_ERROR)):
        opened._checkpoint_documents(choice, serving)


def test_qwen4_plan_and_export_nested_embedding_and_mtp_layers(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fractions import Fraction
    import inspect
    from tessera.alphabet import grid_for_name
    from tessera.embedding_layout import EmbeddingLayout
    from tessera.grammar import bresenham_rate_schedule
    from tessera.manifest import BodyKind, RotationState, ScalePlaneKind, body_rate_cap
    from tessera.wire_recipes import served_recipe
    from prismaquant.pact_campaign_plan import _embedding_resident_bytes, build_campaign_plan, export_plan
    from prismaquant.pact_campaign_roles import tessera_supports_mtp_export

    # Closed-form _embedding_resident_bytes matches T#2755 EmbeddingLayout.resident_bytes() (+ 8 * groups on E2M1x2).
    assert "8 * groups" in inspect.getsource(EmbeddingLayout.resident_bytes)
    for gname, q in (("E2M1x2", 896), ("E4M3", 1024), ("BF16", 1024)):
        grid = grid_for_name(gname)
        rec = served_recipe(grid, q)
        rates = bresenham_rate_schedule(Fraction(q * grid.arity, 256), 256, cap=body_rate_cap(BodyKind.WINDOW, grid))
        meta = SimpleNamespace(rows=512, columns=256, grid=grid, body=BodyKind.WINDOW, rates=rates,
                               release_positions=0, has_diagonals=False, rotation=RotationState.NONE,
                               manifest=SimpleNamespace(window_bits=rec.window_bits, geometry=SimpleNamespace(half_weights=16),
                                                        scale_plane=SimpleNamespace(kind=rec.scale_plane, table=range(16) if rec.scale_plane == ScalePlaneKind.LUT else ())))
        assert _embedding_resident_bytes(gname, q, 512, 256, 1) == [EmbeddingLayout(meta, 0, 512).resident_bytes()]

    model = tmp_path / "qwen4"
    model.mkdir()
    cfg = dict(architectures=["Qwen4MoeForConditionalGeneration"], model_type="qwen4_moe",
               vision_config=dict(model_type="clip_vision_model"),
               text_config=dict(model_type="qwen4_moe_text", num_hidden_layers=1, num_experts=2, hidden_size=256,
                                vocab_size=512, moe_intermediate_size=256, tie_word_embeddings=False,
                                mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False,
                                mtp=dict(num_hidden_layers=1, layer_types=["full_attention"], rope_theta=10_000_000)))
    (model / CONFIG).write_bytes(codec.encoded(cfg))
    z = lambda *s: torch.zeros(*s, dtype=torch.bfloat16)
    tensors = {
        "model.language_model.embed_tokens.weight": z(512, 256), "lm_head.weight": z(512, 256),
        "model.language_model.norm.weight": z(256), "model.language_model.layers.0.self_attn.o_proj.weight": z(256, 256),
        "model.language_model.layers.0.mlp.experts.gate_up_proj": z(2, 512, 256),
        "model.language_model.layers.0.mlp.experts.down_proj": z(2, 256, 256), "model.language_model.layers.0.mlp.gate.weight": z(2, 256),
        "mtp.layers.0.mlp.experts.gate_up_proj": z(2, 512, 256), "mtp.layers.0.mlp.experts.down_proj": z(2, 256, 256),
        "mtp.layers.0.mlp.gate.weight": z(2, 256), "mtp.fc_embedding.weight": z(256, 256), "mtp.pre_fc_norm_embedding.weight": z(256),
        **{f"mtp.layers.0.self_attn.{p}_proj.weight": z(256, 256) for p in ("q", "k", "v", "o")},
        **{f"mtp.layers.0.mlp.shared_expert.{p}_proj.weight": z(256, 256) for p in ("gate", "up", "down")},
    }
    save_torch_file(tensors, model / "model.safetensors")
    fp8_t2 = f"{FP8}_R1024@e4m3_per_row_unfloored_t2"
    plan_spec = dict(model="qwen4", tensor_parallel=1, lane="tessera", packed_source_layout="out_first_chunked",
                     candidate_formats=dict(dense=[FORMATS[2]], routed_moe=[FORMATS[2]]),
                     embedding_format=f"{FP4}_R896", mtp_formats=dict(routed_moe=fp8_t2, dense=FORMATS[2]))
    # Fail-closed gates (always run, never skipped): pre-T#2765 (also non-Qwen4), pre-T#2755, pre-T#2747 PR 3, pre-T#2756.
    monkeypatch.setattr("prismaquant.pact_campaign_roles._tessera_embedding_cached_export_capable", lambda: False)
    with pytest.raises(ValueError, match="embedding_gather with --cached-units"):
        build_campaign_plan(plan_spec, tmp_path, tmp_path / "pre_cached")
    monkeypatch.setattr("prismaquant.pact_campaign_roles._tessera_embedding_cached_export_capable", lambda: True)
    monkeypatch.setattr("prismaquant.pact_campaign_roles._selective_embedding_owners", dict)
    with pytest.raises(ValueError, match="no admitted VocabParallelEmbedding"):
        build_campaign_plan(plan_spec, tmp_path, tmp_path / "pre_sel")
    monkeypatch.setattr("prismaquant.pact_campaign_roles._selective_embedding_owners",
                        lambda: {"Qwen4MoeForConditionalGeneration": "language_model.model.embed_tokens"})
    monkeypatch.setattr("prismaquant.pact_campaign_roles._mtp_export_architectures", dict)
    with pytest.raises(ValueError, match="exporter does not support mtp_formats"):
        build_campaign_plan(plan_spec, tmp_path, tmp_path / "pre_mtp_exp")
    monkeypatch.setattr("prismaquant.pact_campaign_roles._mtp_export_architectures",
                        lambda: {"Qwen4MoeForConditionalGeneration": "Qwen4ExpMTP"})
    assert not tessera_supports_mtp_export(("DeepseekV4ForCausalLM",))
    monkeypatch.setattr("prismaquant.pact_campaign_roles._tessera_qwen4_mtp_wires_capable", lambda: False)
    with pytest.raises(ValueError, match="quantized Qwen4 MTP"):
        build_campaign_plan(plan_spec, tmp_path, tmp_path / "pre_mtp_srv")
    monkeypatch.setattr("prismaquant.pact_campaign_roles._tessera_qwen4_mtp_wires_capable", lambda: True)

    out = tmp_path / "planned"
    build_campaign_plan(plan_spec, tmp_path, out)
    plan, topo = _json(out / "plan_inputs.json"), _json(out / "topology.json")
    emb_res = _embedding_resident_bytes("E2M1x2", 896, 512, 256, 1)
    assert plan["embedding"] == dict(
        tensor="model.language_model.embed_tokens.weight", owner="model.language_model.embed_tokens",
        runtime_module="language_model.model.embed_tokens", format=f"{FP4}_R896",
        entry={"grid": "E2M1x2", "q256": 896}, shape=[512, 256], resident_bytes_by_rank=emb_res,
    )
    assert topo["fixed_resident"] == [sum(plan["fixed_source_bytes"].values()) + emb_res[0]]
    from prismaquant.pact_campaign_io import captured_trace
    variable = plan_spec.copy()
    formats = [variable.pop("embedding_format"), BF + "_R1536", "BF16"]
    variable["candidate_formats"] = variable["candidate_formats"] | dict(embedding=formats)
    capture = dict(image="teacher@sha256:" + "a"*64)
    variable["environment"] = dict(capture=capture, serving=dict(image=QWEN4_IMAGE),
                                   producers={"aarch64-cuda": QWEN4_IMAGE})
    build_campaign_plan(variable, tmp_path, tmp_path / "variable")
    dynamic = _json(tmp_path / "variable/plan_inputs.json")
    assert (tmp_path / "variable/topology.json").read_bytes() == (out / "topology.json").read_bytes()
    old = tmp_path / "old"
    wider = dict(plan_spec["candidate_formats"], routed_moe=[FORMATS[2], BF + "_R768"])
    build_campaign_plan(dict(plan_spec, candidate_formats=wider), tmp_path, old)
    prior = _json(old / "plan_inputs.json")
    prior["environment"] = dict(capture=capture, serving=dict(image="old@sha256:" + "b"*64))
    assert prior["topology_sha256"] != dynamic["topology_sha256"]
    pins = {key: write(tmp_path, key, key.encode()) for key in ("fit_ids", "gate_ids", "source_files")}
    inputs = dict(pins, image=capture["image"], environment=prior["environment"],
                  plan_inputs=_replace(tmp_path, "old/plan_inputs.json", prior),
                  topology=dict(path="old/topology.json", sha256=prior["topology_sha256"]))
    trace = write(tmp_path, "routes", b"captured routes")
    spec = dict(pins, route_capture=_replace(tmp_path, "routes.json", dict(inputs=inputs, routing_traces=trace)),
                routing_traces=trace, plan_inputs=dict(path="variable/plan_inputs.json", sha256=codec.sha256(dynamic)),
                topology=dict(path="variable/topology.json", sha256=dynamic["topology_sha256"]))
    assert captured_trace(dynamic, spec, tmp_path) == trace
    assert dynamic["quantizable_params"] == plan["quantizable_params"] + 512 * 256
    assert dynamic["unquantizable_unique_params"] == plan["unquantizable_unique_params"] - 512 * 256
    assert dynamic["fixed_source_bytes"] == plan["fixed_source_bytes"] and FIXED not in dynamic["fixed_source_bytes"]
    assert set(plan["mtp_plan"]["formats"]) == {
        "mtp.layers.0.mlp.experts", "mtp.layers.0.self_attn.qkv_proj", "mtp.layers.0.self_attn.o_proj",
        "mtp.layers.0.mlp.shared_expert.gate_up_proj", "mtp.layers.0.mlp.shared_expert.down_proj",
    }
    assignment = {u: FORMATS[2] for b in topo["blocks"] for u in b["members"]}
    exp_spec = dict(topology=dict(path="planned/topology.json", sha256=file_sha256hex(out / "topology.json")),
                    plan_inputs=dict(path="planned/plan_inputs.json", sha256=file_sha256hex(out / "plan_inputs.json")),
                    assignment=_replace(tmp_path, "assign.json", assignment), platform="blackwell")
    exp_out = tmp_path / "exported"
    export_plan(exp_spec, tmp_path, exp_out)
    exported = _json(exp_out / "plan.json")
    assert exported["model.language_model.embed_tokens.weight"] == {"grid": "E2M1x2", "q256": 896}
    assert exported["mtp.layers.0.mlp.experts"]["source_layout"] == "out_first_chunked"
    with pytest.raises(ValueError, match="a16 excludes MTP format"):
        export_plan(exp_spec | {"platform": "ampere"}, tmp_path, tmp_path / "exp_a16")
    with pytest.raises(ValueError, match="cannot declare an activation contract"):
        build_campaign_plan(plan_spec | {"embedding_format": f"{FP4}_R896{T2}"}, tmp_path, tmp_path / "bad_emb")
    # #6077: a TP2 plan keeps the rank shape of each MTP unit. The rank-frame slicer cuts the MTP frames with them.
    from prismaquant.serving_profile_data import TensorParallelSpec

    assert plan["rank_shapes"] == {} and "rank_shapes" not in plan["mtp_plan"]
    placement = TensorParallelSpec.from_dict(dict(world_size=2, rules=[
        dict(kind="column", when={"regex": r"\.(q_proj|k_proj|v_proj|qkv_proj|gate_proj|up_proj|gate_up_proj)$"}),
        dict(kind="row", when={"regex": r"\.(o_proj|down_proj)$"})]))
    monkeypatch.setattr("prismaquant.serving_profile_data.load_serving_profile_metadata",
                        lambda _: SimpleNamespace(tensor_parallel=placement))
    fp8 = dict(dense=[FORMATS[1]], routed_moe=[FORMATS[1]])
    build_campaign_plan(plan_spec | dict(tensor_parallel=2, serving_profile="fixture", candidate_formats=fp8,
                                         mtp_formats={k: v[0] for k, v in fp8.items()},
                                         fixed_resident_by_rank=_replace(tmp_path, "resident.json", [0, 0])),
                        tmp_path, tmp_path / "planned_tp2")
    tp2 = _json(tmp_path / "planned_tp2" / "plan_inputs.json")
    mtp_units = [unit for members in tp2["mtp_plan"]["members"].values() for unit in members]
    assert tp2["mtp_plan"]["members"].keys() == plan["mtp_plan"]["members"].keys() and "rank_shapes" not in tp2["mtp_plan"]
    assert set(mtp_units) <= tp2["rank_shapes"].keys()
    assert tp2["rank_shapes"]["mtp.layers.0.self_attn.o_proj"] == [256, 128]
    assert tp2["rank_shapes"]["mtp.layers.0.self_attn.q_proj"] == [128, 256]


def test_package_embedding_gather_and_quantized_mtp_exact_resident_budget(tmp_path, monkeypatch, capsys):
    from prismaquant.pact_campaign_plan import _embedding_resident_bytes

    monkeypatch.setattr("prismaquant.pact_campaign_roles._tessera_qwen4_mtp_vocab_capable", lambda: True)
    monkeypatch.setattr("prismaquant.pact_campaign_roles._tessera_qwen4_mtp_wires_capable", lambda: True)
    monkeypatch.setattr("prismaquant.pact_campaign_roles._selective_embedding_owners",
                        lambda: {"Qwen4MoeForConditionalGeneration": "language_model.model.embed_tokens"})
    emb_res = _embedding_resident_bytes("E2M1x2", 896, 512, 256, 1)[0]
    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    spec = _make_campaign(ok_dir, monkeypatch, fixed_head=True, mtp_residency=True,
                          embed_format=f"{FP4}_R896", mtp_wire_format=FORMATS[1])
    import threading
    from pathlib import Path
    from prismaquant import pact_campaign_package as package
    audited, froze = [], []
    audit, freeze = package.audit_wires, package.freeze_file
    monkeypatch.setattr(package, "audit_wires", lambda d, m, **kw: audited.append((d, set(m))) or audit(d, m, **kw))
    monkeypatch.setattr(package, "freeze_file",
                        lambda *a: froze.append((Path(a[1]).parent.name, threading.current_thread().name)) or freeze(*a))
    root = _package(ok_dir, spec)
    # The sidecars are audited in the frozen copies, not the live export (no window between audit and freeze).
    sidecars = {"model.language_model.embed_tokens", "mtp.layers.0.self_attn.o_proj"}
    assert audited and all(d.name.startswith(".arm-") and m <= sidecars for d, m in audited)
    assert sidecars <= set().union(*(m for _, m in audited))
    arm_freezes = [thread for parent, thread in froze if parent.startswith(".arm-")]
    assert arm_freezes and all(thread.startswith("pq-io") for thread in arm_freezes)  # export shards freeze on the IO pool
    verify_revision_trees(root)
    opened, serving = _open(root), _json(root / "catalog" / SERVING)
    assert opened.components["base"]["resident_bytes"] == gb_bytes("19") + emb_res
    a16 = opened.select(gb_bytes("22"), "a16", vision=False, mtp=False)
    assert "embed-tokens-tessera_e2m1_k2_r896.safetensors" in a16.shards
    assert a16.resident_bytes == gb_bytes("20.7") + emb_res
    fp8_mtp = opened.select(gb_bytes("22"), "fp8", vision=False, mtp=True)
    assert {"embed-tokens-tessera_e2m1_k2_r896.safetensors", "mtp-frame-000.safetensors"} <= set(fp8_mtp.shards)
    items = opened._checkpoint_documents(fp8_mtp, serving)[MANIFEST]["totals"]["per_rank"]["ranks"][0]["items"]
    assert items["embedding_gather_bytes"] == emb_res and items["mtp_draft_embed_head_duplicate_bytes"] == 0
    with pytest.raises(ValueError, match="a16 excludes an MTP wire format"):
        opened.select(gb_bytes("22"), "a16", vision=False, mtp=True)
    # Stage 2 fixed_floor whose embedding resident bytes differ (e.g. BF16 or missing) fails closed at packaging.
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    bad_spec = _make_campaign(bad_dir, monkeypatch, fixed_head=True, mtp_residency=True,
                              embed_format=f"{FP4}_R896", embed_resident_delta=1024)
    with pytest.raises(SystemExit, match="2"):
        _package(bad_dir, bad_spec)
    assert "Stage 2 fixed floor embedding resident bytes" in capsys.readouterr().err
    # An export whose embedding bytes differ from the Stage 2 price fails closed, also at the same length
    # (another device, say): Stage 2 priced other bytes than the export wrote.
    other_dir = tmp_path / "other-device"
    other_dir.mkdir()
    priced = bytes_sha256hex(pack_fused([("embed_tokens", 512, bytes(reversed(range(16))))]))
    other = _make_campaign(other_dir, monkeypatch, fixed_head=True, mtp_residency=True,
                           embed_format=f"{FP4}_R896", embed_price_digest=priced)
    with pytest.raises(SystemExit, match="2"):
        _package(other_dir, other)
    assert "served sidecar frame differs from priced wires at model.language_model.embed_tokens" in capsys.readouterr().err


def test_a_companion_ple_package_passes_the_real_verifier_and_rejects_a_changed_manifest(tmp_path, monkeypatch):
    spec = _make_campaign(tmp_path, monkeypatch)
    spec["companion_ple_mode"] = "host_pinned_bf16"
    root = _package(tmp_path, spec)
    upload = verify_revision_trees(root)  # the verifier that publication runs
    path = root / "catalog" / "companion-ple.json"
    assert upload["catalog"]["companion-ple.json"] == dict(bytes=path.stat().st_size, sha256=file_sha256hex(path))
    assert "companion-ple.json" not in upload["main"]
    assert {p.name for p in root.iterdir()} == upload.keys() | {UPLOAD_PLAN}
    original = path.read_bytes()
    assert b"BF16" in original
    path.unlink()
    path.write_bytes(original.replace(b"BF16", b"BF17"))  # one byte of the published file
    with pytest.raises(ValueError, match="file identity"):
        verify_revision_trees(root)
    plan = _json(root / UPLOAD_PLAN)
    plan["revisions"]["catalog"]["companion-ple.json"]["sha256"] = file_sha256hex(path)
    (root / UPLOAD_PLAN).unlink()
    (root / UPLOAD_PLAN).write_bytes(codec.encoded(plan))  # even a re-pinned plan cannot carry a manifest the catalog does not state
    with pytest.raises(ValueError, match="differs from the catalog"):
        verify_revision_trees(root)


def test_release_package_replays_named_assignments_and_hashes(tmp_path, monkeypatch, capsys):
    from prismaquant.pact_continuous_campaign import share_releases

    spec = _make_campaign(tmp_path, monkeypatch, tied=True, pure_text=True)
    refs = spec["variants"]["blackwell"]
    priced, schedule, _, _ = catalog_frontier(tmp_path, refs)
    # Only the low and high evaluations can serve the declared release ladder.
    policy = dict(budgets=[dict(name=n, resident_bytes=cap, formats={BODY: [fmt]}) for n, cap, fmt in
                           (("small", 18*10**9, FORMATS[0]), ("again", 18*10**9, FORMATS[0]),
                            ("large", 20*10**9, FORMATS[2]))])
    catalog = _json(tmp_path / "wires.json")["catalog"]
    plan = _json(tmp_path / "plan.json")
    report = share_releases(policy, schedule, catalog, plan, members=priced["members"], frames=priced["frames"])
    assert report["adjacent_new_wire_bytes"] == [0, 4]
    assert report["unique_role_wire_bytes"] == 5
    assert report["adjacent_new_frame_bytes"] == [0, _prices(BODY, FORMATS[2])[0]]
    assert report["frame_repo_bytes"] == report["repo_bytes"]
    refs.update(release_policy=policy, release_sharing=write(tmp_path, "shared.json", codec.encoded(report)))
    spec["flagship"] = "blackwell-large"
    root = _package(tmp_path, spec)
    verified = verify_revision_trees(root, spec=tmp_path / "hf.json")
    receipt = _json(root / UPLOAD_PLAN)
    ladder = receipt["reuse"]["release_ladders"]["blackwell"]
    small, again, large = ladder["revisions"]
    assert (small, again, large) == ("blackwell-small", "blackwell-again", "blackwell-large")
    assert verified[again] == verified[small]
    shards = [{file_sha256hex(p): p.stat().st_size for p in (root / n).glob("*.safetensors")} for n in (small, large)]
    changed, = shards[1].keys() - shards[0]
    assert ladder["adjacent_new_file_bytes"] == [0, shards[1][changed]]
    assert ladder["unique_packaged_bytes"] == sum((shards[0] | shards[1]).values())
    assert ladder["shared_file_percent"] == 100*len(shards[0])/len(shards[0] | shards[1])
    assert (ladder["release_role_incidences"], ladder["distinct_wire_digests"]) == (4, 3)
    assert ladder["raw_digest_reuse_percent"] == 25
    for name, fmt in ((small, FORMATS[0]), (large, FORMATS[2])):
        modules = _json(root / name / MANIFEST)["modules"]
        assert modules[BODY]["roles"][0]["q256"] == format_lane(fmt)[2]
    print("package_reuse", codec.encoded(ladder).decode())
    index = _open(root).index
    index["tiers"]["blackwell-extra"] = dict(index["tiers"][small], native_revision="blackwell-extra")
    _refuse_rebuilt_tiers(root, index)
    forged = report | {"repo_bytes": 0}
    refs["release_sharing"] = write(tmp_path, "edited.json", codec.encoded(forged))
    with pytest.raises(SystemExit) as refused:
        _package(tmp_path, spec, "bad-shared")
    rejection = capsys.readouterr()
    assert refused.value.code == 2 and "numerical hard-cap replay" in rejection.err
    print(rejection.out)


def test_changed_expert_and_header_charge_whole_file(tmp_path):
    import hashlib
    from prismaquant.pact_campaign_package import _stable_shard
    from prismaquant.pact_checkpoint_reuse import revision_reuse

    files, recipes, before = {}, {}, None
    for revision, values, suffix in (("one", (b"aa", b"zz"), "weight"), ("two", (b"aa", b"zy"), "weight"),
                                     ("three", (b"aa", b"zy"), "renamed")):
        source = tmp_path / revision
        source.write_bytes(b"".join(values))
        parts = {f"experts.{i}.{suffix}": (dict(dtype="U8", shape=[2]), (source, 2*i, 2*i+2)) for i in range(2)}
        name = revision + ".safetensors"
        _, record = _stable_shard(tmp_path / name, parts)
        raw = (tmp_path / name).read_bytes()
        assert record == dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        assert raw != before
        before = raw
        files[revision] = {name: record}
        roles = [dict(cached_blob_sha256=hashlib.sha256(v).hexdigest()) for v in values]
        recipes[name] = dict(modules={"routed": dict(roles=roles)})
    summary = revision_reuse(files, recipes, {"stack": list(files)})["release_ladders"]["stack"]
    sizes = [next(iter(rev.values()))["bytes"] for rev in files.values()]
    assert summary["adjacent_new_file_bytes"] == sizes[1:]
    assert summary["unique_packaged_bytes"] == sum(sizes) and summary["shared_file_percent"] == 0
    assert summary["distinct_wire_digests"] == 3 and summary["release_role_incidences"] == 6


def test_external_release_refuses_cross_block_lut_in_reference_inventory(tmp_path, monkeypatch):
    from prismaquant.pact_campaign_report import _campaign_prices
    from prismaquant.pact_release_schedule import share_releases

    spec = _make_campaign(tmp_path, monkeypatch, shared_lut=True)
    refs = spec["variants"]["blackwell"]
    prices, schedule, frontier, _ = catalog_frontier(tmp_path, refs)
    best = next(point for point in frontier["points"] if point["loss"] == 0)
    assert best["resident_by_rank"] == [gb_bytes("20.6")]
    # The additive reference would count 20.7 GB and exclude this measured optimum.
    policy = dict(budgets=[dict(resident_bytes=gb_bytes("20.6"))])
    report = share_releases(policy, schedule, _json(tmp_path / "wires.json")["catalog"], _json(tmp_path / "plan.json"),
                            members=prices["members"], frames=prices["frames"])
    assert report["independent"]["releases"][0]["b2"] > 0
    refs.update(release_policy=policy, release_sharing=write(tmp_path, "external.json", codec.encoded(report)))
    with pytest.raises(ValueError, match="each resident backing in one block"):
        _campaign_prices(spec, tmp_path)


def test_release_payload_carries_scoped_embedding_and_mtp_wires_once(tmp_path, monkeypatch):
    from prismaquant.pact_campaign_report import _campaign_prices
    from prismaquant.pact_release_schedule import share_releases

    spec = _make_campaign(tmp_path, monkeypatch, fixed_head=True, mtp_residency=True,
                          embed_format=FORMATS[0], mtp_wire_format=FORMATS[1])
    refs = spec["variants"]["blackwell"]
    prices, schedule, _, _ = catalog_frontier(tmp_path, refs)
    plan = _json(tmp_path / "plan.json")
    policy = dict(budgets=[dict(name=name, resident_bytes=24*10**9) for name in ("one", "two")])
    report = share_releases(policy, schedule, _json(tmp_path / "wires.json")["catalog"], plan,
                            members=prices["members"], frames=prices["frames"])
    frames = [pack_fused([("embed_tokens", 512, bytes(range(16)))]), pack_fused([("o_proj", 256, b"\x02"*3)])]
    evidence = report["fixed_payload"]["sidecars"].values()
    assert {digest for proof in evidence for digest in proof["wire_digests"].values()} == set(map(bytes_sha256hex, frames))
    expected = sum(plan["fixed_source_bytes"].values()) + _prices(HEAD, FORMATS[2])[0] + sum(map(len, frames))
    assert report["fixed_payload"]["bytes"] == expected
    for result in (report, report["independent"]):
        assert result["repo_bytes"] == result["frame_repo_bytes"] == expected + _prices(BODY, FORMATS[2])[0]
        assert result["adjacent_new_frame_bytes"] == [0]
    refs.update(release_policy=policy, release_sharing=write(tmp_path, "release.json", codec.encoded(report)))
    _, variants, _, _, _ = _campaign_prices(spec, tmp_path)
    assert [r[0] for r in variants["blackwell"][2]["release_rows"]] == ["one", "two"]

    refs["release_sharing"] = write(tmp_path, "stale.json", codec.encoded(report | {"scope_digest": "f"*64}))
    with pytest.raises(ValueError, match="differs from the priced schedule"):
        _campaign_prices(spec, tmp_path)
    refs["release_sharing"] = write(tmp_path, "restored.json", codec.encoded(report))
    other = spec["variants"]["fp8"]
    doc = _json(tmp_path / other["prices"]["path"])
    sidecar = next(iter(report["fixed_payload"]["sidecars"]))
    wires = doc["frames"][sidecar]["wire_digests"]
    wires[next(iter(wires))] = "a"*64  # Same length, different bytes in the other edition.
    other["prices"] = _replace(tmp_path, other["prices"]["path"], doc)
    summary = _json(tmp_path / other["summary"]["path"]) | dict(prices_sha256=other["prices"]["sha256"])
    other["summary"] = _replace(tmp_path, other["summary"]["path"], summary)
    with pytest.raises(ValueError, match="edition sidecar frame evidence differs"):
        _campaign_prices(spec, tmp_path)


@pytest.mark.parametrize("damage", ["remap", "extra", "omitted", "budget"])
def test_spec_replays_the_grid_before_accepting_rebuilt_trees(packaged, damage):
    root = packaged(pure_text=True)
    index = _open(root).index
    tiers = index["tiers"]
    assert index["flagship"] == "blackwell-min"
    if damage == "remap":
        tiers["blackwell-min"] = dict(tiers["blackwell-max"], native_revision="blackwell-min")
    elif damage == "extra":
        tiers["extra"] = dict(tiers["blackwell-max"], native_revision="extra")
    elif damage == "omitted":
        del tiers["blackwell-max"]
    else:
        tiers["blackwell-min"]["budget_bytes"] += 1
    _refuse_rebuilt_tiers(root, index)


def _refuse_rebuilt_tiers(root, index):
    from prismaquant.pact_campaign_package import _publish_revisions

    forged = root.parent / "rebuilt"
    source = forged / "catalog"
    shutil.copytree(root / "catalog", source)
    (source / INDEX).unlink()
    _replace(source, INDEX, index)
    catalog = _open(forged)
    choices = {n: catalog.select(t["resident_bytes"], t["edition"], release=t.get("release"))
               for n, t in index["tiers"].items() if t["native_revision"]}
    _publish_revisions(forged, source, catalog, _json(source / SERVING),
                       choices | {"main": choices[index["flagship"]]}, (), root.parent, {}, None)
    verify_revision_trees(forged)
    with pytest.raises(ValueError, match="tiers differ from the spec"):
        verify_revision_trees(forged, spec=root.parent / "hf.json")


def test_public_package_requires_a_public_mirror_of_the_priced_image(tmp_path, monkeypatch, capsys):
    spec = _make_campaign(tmp_path, monkeypatch, pure_text=True)
    spec.update(repo_id="rdtand/fixture", base_model="org/base")
    mirror = "ghcr.io/owner/test@" + QWEN4_IMAGE.split("@")[1]
    for i, change in enumerate(({}, dict(public_serving_image="ghcr.io/owner/test@sha256:" + "f"*64))):
        with pytest.raises(SystemExit, match="2"):
            _package(tmp_path, spec | change, f"bad-{i}")
        assert "public_serving_image" in capsys.readouterr().err
    root = _package(tmp_path, spec | dict(public_serving_image=mirror))
    verify_revision_trees(root, spec=tmp_path / "hf.json")
    index = _open(root).index
    assert index["serving_image"] == QWEN4_IMAGE and index["public_serving_image"] == mirror
    card = (root / "main" / REVISION_README).read_text()
    assert mirror in card and QWEN4_IMAGE not in card and "org/base" in card


def test_package_emits_serving_env_and_pinned_memory_receipt(tmp_path, monkeypatch, capsys):
    spec = _make_campaign(tmp_path, monkeypatch, pure_text=True)
    # First package cleanly to read the flagship tier's exact resident_bytes.
    base_root = _package(tmp_path, spec, "base")
    flagship = _open(base_root).index["flagship"]
    resident = _open(base_root).index["tiers"][flagship]["resident_bytes"]
    assert "serving_env" not in _open(base_root).index and "enforce_eager" not in _open(base_root).index
    assert "memory_receipts" not in _open(base_root).index
    assert "--enforce-eager" in (base_root / "main" / REVISION_README).read_text()

    receipt = dict(
        verdict="pass", fallback_dispatches=0, vision=False, mtp=False, enforce_eager=False,
        resident_model_bytes=resident, peak_torch_allocated_bytes=resident + (2 << 30),
        peak_torch_reserved_bytes=resident + (3 << 30), peak_host_bytes=5 << 30,
    )
    ref = write(tmp_path, "hero_bench.json", codec.encoded(receipt))
    updated = spec | dict(serving_env={"VLLM_USE_BREAKABLE_CUDAGRAPH": "0"}, memory_receipts={"main": ref})
    root = _package(tmp_path, updated, "cg")
    verify_revision_trees(root, spec=tmp_path / "cg.json")
    index = _open(root).index
    assert index["serving_env"] == {"VLLM_USE_BREAKABLE_CUDAGRAPH": "0"}
    assert index["enforce_eager"] is False
    assert index["memory_receipts"] == {flagship: dict(
        receipt_sha256=ref["sha256"], enforce_eager=False, peak_gpu_bytes=resident + (2 << 30),
        peak_gpu_reserved_bytes=resident + (3 << 30), peak_host_bytes=5 << 30,
    )}
    assert index["tiers"][flagship]["peak_gpu_bytes"] == resident + (2 << 30)
    assert index["tiers"][flagship]["peak_gpu_reserved_bytes"] == resident + (3 << 30)
    assert index["tiers"][flagship]["peak_host_bytes"] == 5 << 30
    assert index["tiers"][flagship]["peak_uma_bytes"] is None
    card = (root / "main" / REVISION_README).read_text()
    assert "TESSERA_SERVE_MODE=resident VLLM_USE_BREAKABLE_CUDAGRAPH=0 vllm serve " in card
    assert "--enforce-eager" not in card
    assert f"GPU {resident + (2 << 30)} B " in card and f"GPU {resident + (3 << 30)} B " in card
    assert f"host RAM {5 << 30} B " in card and "unmeasured" not in card
    # Verifying against the spec without serving_env or memory_receipts fails closed.
    write(tmp_path, "drop_env.json", codec.encoded(updated | dict(serving_env={}, enforce_eager=False)))
    with pytest.raises(ValueError, match="launch settings differ"):
        verify_revision_trees(root, spec=tmp_path / "drop_env.json")
    write(tmp_path, "drop_mem.json", codec.encoded(spec | dict(serving_env={"VLLM_USE_BREAKABLE_CUDAGRAPH": "0"})))
    with pytest.raises(ValueError, match="memory receipts differ"):
        verify_revision_trees(root, spec=tmp_path / "drop_mem.json")
    # Explicit enforce_eager=True with VLLM_USE_BREAKABLE_CUDAGRAPH=0 round-trips cleanly.
    eager_ref = write(tmp_path, "hero_eager.json", codec.encoded(receipt | dict(enforce_eager=True)))
    eager_spec = spec | dict(serving_env={"VLLM_USE_BREAKABLE_CUDAGRAPH": "0"}, enforce_eager=True,
                             memory_receipts={flagship: eager_ref})
    eager_root = _package(tmp_path, eager_spec, "cg_eager")
    verify_revision_trees(eager_root, spec=tmp_path / "cg_eager.json")
    assert _open(eager_root).index["enforce_eager"] is True
    assert "--enforce-eager" in (eager_root / "main" / REVISION_README).read_text()
    # Package-spec engine_options.compilation_config disables eager and emits --compilation-config; conflicts/unknowns fail closed.
    comp_spec = spec | dict(engine_options={"compilation_config": {"mode": "NONE", "cudagraph_mode": "FULL_DECODE_ONLY"}})
    comp_root = _package(tmp_path, comp_spec, "cg_comp")
    verify_revision_trees(comp_root, spec=tmp_path / "cg_comp.json")
    assert _open(comp_root).index["enforce_eager"] is False
    comp_md = (comp_root / "main" / REVISION_README).read_text()
    assert "--compilation-config" in comp_md and "--enforce-eager" not in comp_md
    with pytest.raises(ValueError, match="launch settings differ"):
        verify_revision_trees(comp_root, spec=tmp_path / "base.json")
    capsys.readouterr()
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec | dict(engine_options={"unknown_flag": 1}), "bad_opt")
    assert "unknown spec engine option" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec | dict(engine_options={"compilation_config": {"mode": "NONE"}}, enforce_eager=True), "bad_conflict")
    assert "conflicts with compilation_config" in capsys.readouterr().err


def _reject_hydration(*args):
    pytest.fail("a catalog-pinned member was hydrated")


def _minor9_export(root, swap=False):
    from tessera.shared_alphabet import SIDECAR_NAME, checkpoint_sidecar
    from tests.pact_shared_fixtures import shared_unit

    full, stored, key, table = shared_unit(FORMATS[2])
    cached = bytes_sha256hex(full)
    if swap:
        _, other, other_key, _ = shared_unit(FORMATS[2], "swap")
        assert key == other_key and len(stored) == len(other) and stored != other
        stored = other
    frame = pack_fused([("weight", 32, stored)])
    save_file({"proj.wire_bytes": np.frombuffer(frame, np.uint8)}, root / "model.safetensors")
    raw, record = checkpoint_sidecar({key: table})
    (root / SIDECAR_NAME).write_bytes(raw)
    role = dict(tensor="proj.weight", role="weight", rows=32, cols=256, q256=1024,
                blob_bytes=len(stored), cached_blob_sha256=cached)
    manifest = dict(modules=dict(proj=dict(family="TESSERA_BF16", roles=[role], container_bytes=len(frame))),
                    shared_alphabets=record, totals=dict(shared_alphabet_bytes=len(raw), on_disk_bytes=len(frame)+len(raw)))
    pin = dict(stored_blob_bytes=len(stored), stored_blob_sha256=bytes_sha256hex(stored), shared_alphabet_sha256=key)
    return manifest, dict(shared_alphabets=record, stored_blobs={cached: pin})


@pytest.mark.parametrize("fmt,options,minor", [
    (FORMATS[2], {}, 9), (FORMATS[0], dict(scale_grid="po2"), 10), (FORMATS[2], dict(window_source="student_t5"), 11),
])
def test_stored_blob_verifies_every_shared_alphabet_minor(fmt, options, minor):
    """Minors 10 (scale grid) and 11 (non-Gaussian table) resolve the table length through the module's grid memo."""
    from tessera.container import parse_head
    from tessera.errors import TesseraError
    from prismaquant.pact_checkpoint_files import TableUse, _verify_shared_blob
    from tests.pact_shared_fixtures import shared_unit

    _, stored, key, table = shared_unit(fmt, **options)
    pin = dict(stored_blob_bytes=len(stored), stored_blob_sha256=bytes_sha256hex(stored), shared_alphabet_sha256=key)
    tables = TableUse({key: table})
    assert parse_head(stored).schema_minor == minor
    _verify_shared_blob(stored, pin, tables, "bad blob")
    assert tables.used == {key} and tables.grids["__window_grid"]
    with pytest.raises(ValueError, match="bad blob"):
        _verify_shared_blob(stored, pin | dict(stored_blob_bytes=len(stored) + 1), tables, "bad blob")
    for other in (8, 12):  # Tessera reads no shared table below minor 9 and no minor above 11.
        with pytest.raises(TesseraError):
            _verify_shared_blob(stored[:10] + bytes([other]) + stored[11:], pin, tables, "bad blob")


def _minor9_prices(root, degree, *, swap=False, legacy=False):
    """One CPU worker, two 32 by 256 units and at most two simulated ranks. Budget 1 GiB."""
    from safetensors.torch import save
    from prismaquant.pact_campaign_plan import deployed
    from prismaquant.pact_campaign_prices import assemble_prices
    from prismaquant.pact_campaign_receipt import assemble_stage2
    from prismaquant.pact_checkpoint_files import wire_census
    from prismaquant.tessera_runtime_contract import installed_runtime_snapshot
    from tests.pact_shared_fixtures import shared_unit
    from tests.pact_v2_fixtures import BF16_LAUNCH, QWEN4_ARCH, QWEN4_CODE

    def put(name, doc):
        return write(root, name, codec.encoded(doc))

    fmt = FORMATS[2]
    full, stored, key, _ = shared_unit(fmt)
    cached = bytes_sha256hex(full)
    topo = put("topology", dict(blocks=[dict(module="proj", members=["proj"], group_name="proj", layer_index=0,
        operator_suffix="proj", input_alias="input", candidate_formats=[[fmt, fmt]])], edges=[], fixed_wire_manifest={}))
    rows = 32 // degree
    plan = dict(tensor_parallel=degree, topology_sha256=topo["sha256"], stacks={}, fixed_members={}, expert_units={},
                architectures=[QWEN4_ARCH], source_keys=dict(proj="proj.weight"), producer_modules=dict(proj="proj"),
                rank_shapes=dict(proj=[rows, 256]))
    plan["runtime_modules"] = dict(proj=profile_from_config(plan).to_vllm_internal_name("proj"))
    plan_ref = put("plan", plan)
    row = dict(blob_sha256=cached, source_wire_sha256=cached, blob_bytes=len(full), shared_alphabet_sha256=key,
               stored_blob_sha256=bytes_sha256hex(stored), stored_blob_bytes=len(stored))
    catalog = dict(plan_inputs=plan_ref, catalog={fmt: {"proj": row}})
    files = put("source", {"model.safetensors": "1"*64})
    fit = write(root, "fit", save({"input_ids": torch.tensor([[1, 2], [3, 4]])}))
    gate = write(root, "gate", save({"input_ids": torch.tensor([[5, 6], [7, 8]])}))
    snapshot = installed_runtime_snapshot()
    runtime = dict(**QWEN4_CODE, tp=degree, image_digest=QWEN4_IMAGE.split("@")[1], contract_sha256=snapshot.sha256,
                   packages={}, execution_mode="eager", flags={}, decode_once="0")
    measurement = dict(source_files_sha256=files["sha256"], plan_inputs_sha256=plan_ref["sha256"], split="fit",
                       ids_sha256=fit["sha256"], routing_sha256=None, phases={P: dict(windows=[0], context_length=2)}, reps=8)
    manifest, binding = _minor9_export(root, swap)
    modules, _ = deployed(plan, read_pin(root, topo), manifest)
    manifest_ref = put("manifest", manifest)
    frames = [dict(proj={"proj.wire_bytes": dict(bytes=100)}) for _ in range(degree)]
    binding.update(manifest_sha256=manifest_ref["sha256"], plan_inputs_sha256=plan_ref["sha256"],
                   source_files_sha256=files["sha256"], rank_frames=frames if degree > 1 else [])
    if legacy:
        del binding["stored_blobs"]
    arm = dict(manifest=manifest_ref, export_binding=put("export_binding.json", binding), census=[], trials=[])
    wires = wire_census(root, modules, manifest, binding)
    draw = dict(isolated=dict(proj=1), left={}, right={}, joined={}, whole=1)
    trials = [dict(phase=P, rep=i, order=["proj"], A=draw, B=draw) for i in range(8)]
    for rank in range(degree):
        prefix = f"rank{rank}/" if rank else ""
        label = f"{prefix}{fmt}/proj"
        op = op_row(BF, "proj", ["proj"], [1024], rank=rank) | dict(role_rows=[rows], columns=256,
            activation_contract="bf16_unquantized", quantizer="bf16_unquantized", launches={P: BF16_LAUNCH})
        launch = dict(kind="dense", state="served", reason=None, symbol=BF16_LAUNCH[0], decoder=BF16_LAUNCH[1],
            shape=f"M2:N{rows}:K256", platform="sm_121", contract="bf16_unquantized", policy="TESSERA_BF16:resident")
        backings = [dict(rank=rank, backing=m, byte_count=n, owners=[dict(operator=k, module=m, tensor="weight")])
                    for k, m, n in [(label, "proj", 100), (prefix+"stock", "norm", 8)]]
        census = dict(**wires, arm="body", rank=rank, placement=dict(layout="uniform"), runtime=runtime,
            operators={label: op}, backings=backings, native_extensions={"fixture.so": "a"*64}, fixed_modules=["norm"],
            resident_cuda_bytes=108, checkpoint_manifest_sha256=manifest_ref["sha256"], isolated_stream_prime_cycles=2000,
            measurement=measurement, launch_records={P: dict(proj=launch)})
        if not legacy:
            census["export_binding_sha256"] = arm["export_binding"]["sha256"]
        if degree > 1:
            census.update(rank_wire_bytes=dict(proj=100), rank_frames_sha256=codec.sha256(frames[rank]))
        arm["census"].append(put(f"c{rank}", census))
        arm["trials"].append(put(f"t{rank}", dict(census_sha256=arm["census"][-1]["sha256"], prime_cycles=2000,
                                                rows=trials, measurement=measurement)))
    common = dict(plan_inputs=plan_ref, topology=topo, image=QWEN4_IMAGE, catalog=put("catalog", catalog))
    request = dict(**common, arms=dict(body=arm), fit_ids=fit, gate_ids=gate, source_files=files,
                   scope=dict(checkpoint_kind="operator_fixture"))
    stage = root / "stage2"
    if swap:
        with pytest.raises(ValueError, match="stored_blobs"):
            assemble_stage2(request, root, root / "refused")
        # Seal the forged census and trials together. Give pricing the authentic Stage 1 evidence.
        row.update(binding["stored_blobs"][cached])
        request["catalog"] = put("forged", catalog)
    assemble_stage2(request, root, stage)
    receipt = _json(stage / "commingling_penalties.json")
    assert read_pin(stage, receipt["evidence"]["export/body"]) == binding
    if legacy:
        del receipt["evidence"]["export/body"]
    if swap:
        receipt["evidence"]["producer_catalog"] = write(stage, "authentic", (root / "catalog").read_bytes())
    b2 = put("b2", dict(plan_inputs_sha256=plan_ref["sha256"], weights_sha256="1"*64, routing_traces_sha256=None,
        fit_ids_sha256=fit["sha256"], total_seqs=2, k_probes=1, seed_base=42, seq_len=2, token_scope="fixture",
        gate_estimator="swiglu_finite_delta_v1", probe_distribution="fixture", temperature=1, components=["W", "A", "WA"],
        per_unit={"proj": {fmt: dict(b2=1, shape=[32, 256], wire_sha256=cached)}}))
    spec = dict(**common, scope=file_ref(stage / "scope.json"), receipt=put("stage2/receipt", receipt), sensitivity=[b2],
                runtime_contract=write(root, "contract", snapshot.raw), trial_evidence="trace")
    def qualify(*args, **kwargs):
        return dict(agreement=dict(agrees=True), problems=[], platform="sm_121")
    assemble_prices(spec, root, root / "prices", qualify, lambda info: None)
    if legacy:
        # A TP1 protocol can name a stored map even when the receipt lacks export evidence.
        _, other = _minor9_export(root, swap=True)
        evidence = receipt["evidence"]
        protocol = read_pin(stage, evidence["protocol"])
        protocol["arms"]["body"]["export_binding"] = put("swapped-binding", binding | other)
        evidence["protocol"] = write(stage, "swapped-protocol", codec.encoded(protocol))
        receipt["scope"]["protocol_sha256"] = evidence["protocol"]["sha256"]
        backings = read_pin(stage, evidence["resident_tensors"])
        backings["scope_sha256"] = ComminglingScope.parse(receipt["scope"]).digest()
        evidence["resident_tensors"] = write(stage, "swapped-backings", codec.encoded(backings))
        forged = dict(spec, scope=put("swapped-scope", receipt["scope"]), receipt=put("stage2/swapped", receipt))
        with pytest.raises(ValueError, match="census omits export binding"):
            assemble_prices(forged, root, root / "refused", qualify, lambda info: None)
    return spec, modules, census


@pytest.mark.parametrize("degree,legacy", [(1, False), (2, False), (1, True)])
def test_stage2_checks_stored_blobs_against_stage1(tmp_path, degree, legacy):
    _, _, census = _minor9_prices(tmp_path, degree, legacy=legacy)
    prices = _json(tmp_path / "prices/prices.json")
    assert prices["stored_frames"][FORMATS[2]+"/proj"] == census["wire_digests"]
    if not legacy:
        forged = tmp_path / "swapped"
        forged.mkdir()
        with pytest.raises(ValueError, match="stored_blobs"):
            _minor9_prices(forged, degree, swap=True)
        assert (forged / "stage2/receipt").exists() and not (forged / "prices/prices.json").exists()


def test_served_modeled_member_uses_stage1_instead_of_the_export_binding(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from prismaquant.pact_campaign_gold import score_window, served_arm
    from prismaquant.pact_campaign_roles import modeled_roles_digest

    def put(name, doc):
        return write(tmp_path, name, codec.encoded(doc))

    inputs, modules, census = _minor9_prices(tmp_path, 1)
    scope = ComminglingScope.parse(read_pin(tmp_path, inputs["scope"]))
    plan = read_pin(tmp_path, inputs["plan_inputs"])
    fmt, label = FORMATS[2], FORMATS[2]+"/proj"
    prices = _json(tmp_path / "prices/prices.json")
    del prices["stored_frames"]
    frame = prices["frames"][label]
    frame.update(reference_operators=[label], launches={label: census["operators"][label]["launches"]},
                 roles_sha256=modeled_roles_digest(modules["proj"]["roles"]))
    point = dict(point_id="one", assignment=dict(proj=fmt), resident_by_rank=[108], wire_bytes=frame["container_bytes"])
    frontier = dict(points=[point], scope_digest=scope.digest(), phase_labels=[P], workload=dict(phases=[[2, 1]]),
                    schedule_sha256=prices["schedule"]["sha256"], caps=dict(resident=[108]))
    gate = file_ref(tmp_path / "gate")
    np.save(tmp_path / "window.npy", np.log([[0.92] + [0.01]*8]))
    window = dict(path="window.npy", sha256=file_sha256hex(tmp_path / "window.npy"), byte_count=200, dtype="float64", shape=[1, 9])
    teacher = dict(scope_digest=scope.digest(), gate_ids_sha256=gate["sha256"], model_sha256=scope.checkpoint_sha256,
                   stored_dtype="float64", shape=[2, 1, 9], vocab_size=9, windows=[window, window])
    spec = dict(**inputs, kind="pact", arm="body", case="case", point_id="one", checkpoint=str(tmp_path), gate_ids=gate,
        source_files=file_ref(tmp_path / "source"), teacher_logits=put("teacher", teacher), prices=put("modeled", prices),
        frontier=put("frontier", frontier), proposal=put("proposal", {"__prismaquant__": {"prefill_frontier_replay": point}}))
    monkeypatch.setattr("prismaquant.pact_campaign_gold.cell_attests_launch", lambda *a, **kw: True)
    monkeypatch.setattr("prismaquant.pact_campaign_control.require_spark_host", lambda: None)
    generated = SimpleNamespace(token_ids=[0], logprobs=[{0: SimpleNamespace(logprob=-np.log(9))}])

    def forward(*args, **kwargs):
        return [dict(rank=0, records=census["launch_records"][P])], [SimpleNamespace(outputs=[generated])]

    def call(method, **kwargs):
        if method == "logits":
            logits = torch.zeros(2, 9)
            logits[0, int(kwargs["tokens"][0] == 5)] = 1
            probe = SimpleNamespace(rank=0, hidden=logits, score_logits=lambda x: (x, dict(records={}, fallback_dispatches=0)))
            return [score_window(probe, **kwargs)]
        return [dict(extensions=census["native_extensions"], inventory=census)[method]]

    def serve(output, receipt):
        served_arm(dict(spec, receipt=receipt, export_binding=file_ref(tmp_path / "export_binding.json")),
                   tmp_path, output, plan, modules, point["assignment"], census["runtime"], call, forward,
                   [dict(proj=label)], file_ref(tmp_path / "manifest"), scope, {}, contract_raw=(tmp_path / "contract").read_bytes())

    legacy = read_pin(tmp_path, inputs["receipt"])
    del legacy["evidence"]["producer_catalog"]
    serve(tmp_path / "legacy", put("stage2/legacy", legacy))
    monkeypatch.setattr("tessera.shared_alphabet.hydrate_shared_alphabet", _reject_hydration)
    serve(tmp_path / "valid", inputs["receipt"])
    metrics = _json(tmp_path / "valid/arm.json")["metrics"]
    assert (metrics["flip_p90"], metrics["flip_margin_0p25"], metrics["flip_margin_2p0_count"]) == (0.5, 0.5, 1)
    assert _json(tmp_path / "valid/served_validation.json")["exported_wire_sha256"] == codec.sha256(census["wire_digests"])
    manifest, binding = _minor9_export(tmp_path, swap=True)
    assert manifest == _json(tmp_path / "manifest")
    _replace(tmp_path, "export_binding.json", _json(tmp_path / "export_binding.json") | binding)
    with pytest.raises(ValueError, match="invalid exported frame"):
        serve(tmp_path / "invalid", inputs["receipt"])
    assert not (tmp_path / "invalid/served_validation.json").exists()


def test_catalog_pins_verify_stored_members_without_changing_the_census(tmp_path, monkeypatch):
    from base64 import b64encode
    from tessera.shared_alphabet import SIDECAR_NAME, checkpoint_sidecar
    from prismaquant.pact_campaign_offload import _stage_cached_units
    from prismaquant.pact_checkpoint_files import TableUse, restored_members, verified_module_tensors, wire_census
    from tests.pact_shared_fixtures import shared_unit

    full, blob, key, table = shared_unit(FORMATS[1])
    cached = bytes_sha256hex(full)
    source = tmp_path / "unit"
    source.write_bytes(full)
    row = dict(blob_bytes=len(full), blob_sha256=cached, source_wire_sha256=cached, identity=dict(unit="proj"),
               rel_path=str(source), stored_blob_bytes=len(blob), stored_blob_sha256=bytes_sha256hex(blob),
               shared_alphabet_sha256=key)
    pins = {}
    external = dict(row, identity=dict(unit="mtp"), rel_path="unit", stored_blob_sha256="f"*64)
    _stage_cached_units(tmp_path, [(None, {FORMATS[1]: {"proj": row}}, {"proj": FORMATS[1]}),
                                   (tmp_path, {FORMATS[1]: {"mtp": external}}, {"mtp": FORMATS[1]})], stored_blobs=pins)
    frame = pack_fused([("weight", 32, blob)])
    wire = "proj.wire_bytes"
    save_file({wire: np.frombuffer(frame, np.uint8)}, tmp_path / "model.safetensors")
    side, record = checkpoint_sidecar({key: table})
    (tmp_path / SIDECAR_NAME).write_bytes(side)
    role = dict(role="weight", rows=32, cols=256, q256=1024, blob_bytes=len(blob), cached_blob_sha256=cached)
    info = dict(source_module="proj", roles=[role], container_bytes=len(frame), family="TESSERA_FP8", q256=1024)
    manifest = dict(shared_alphabets=record, totals=dict(shared_alphabet_bytes=len(side), on_disk_bytes=len(frame)+len(side)))
    binding = dict(shared_alphabets=record)
    digests = {wire: bytes_sha256hex(frame)}
    expected = dict(wire_digests=digests, wire_container_bytes={"proj": len(frame)}, shared_alphabets=record,
                    shared_alphabet_bytes=len(side), alphabet_refs={"proj": [key]},
                    alphabet_tables={key: b64encode(table).decode("ascii")})
    assert wire_census(tmp_path, {"proj": info}, manifest, binding) == expected
    assert list(restored_members(frame, info, [role], {key: table}, "invalid")) == [source.read_bytes()]
    monkeypatch.setattr("tessera.shared_alphabet.hydrate_shared_alphabet", _reject_hydration)
    assert wire_census(tmp_path, {"proj": info}, manifest, dict(binding, stored_blobs=pins)) == expected
    scheme = dict(family="TESSERA_FP8", structure="dense", grid="E4M3", body="WINDOW", plane="CHANNEL",
                  q256=1024, rows=32, columns=256, roles=[["weight", 32]], wire_bytes=len(frame))
    group = dict(format="TESSERA", targets=["proj"], scheme=scheme)
    use = TableUse({key: table})

    def verify(stored, pinned):
        return verified_module_tensors("proj", info, group, tmp_path, {wire: "model.safetensors"}, {wire}, {},
                                       head=False, tables=use, stored=stored, pinned_wires=pinned, stored_blobs=pins)

    _, (path, begin, end) = verify(digests, digests)[wire]
    assert use.used == {key} and (tmp_path / path).read_bytes()[begin:end] == frame
    with pytest.raises(ValueError, match="stored wire digest"):
        verify({wire: "0"*64}, digests)
    with pytest.raises(ValueError, match="wire content"):
        verify(digests, {wire: "0"*64})


def test_stored_blob_types_and_direct_roles():
    from prismaquant.pact_checkpoint_files import _checked_members, require_stored_blobs
    from tests.pact_shared_fixtures import shared_unit

    full, blob, key, table = shared_unit(FORMATS[1])
    cached = bytes_sha256hex(full)
    frame = pack_fused([("weight", 32, blob)])
    role = dict(role="weight", rows=32, blob_bytes=len(blob))
    pin = dict(stored_blob_bytes=len(blob), stored_blob_sha256=bytes_sha256hex(blob), shared_alphabet_sha256=key)

    def check(pins, **fields):
        return list(_checked_members(frame, {}, [role | fields], {key: table}, "bad pin", pinned=True, stored_blobs=pins))

    assert check({None: pin}) == [full]
    for pins in ([], False, {cached: None}, {cached: []}, {cached: dict(pin, stored_blob_bytes=float(len(blob)))},
                 {cached: dict(pin, stored_blob_bytes=True)}, {cached: dict(pin, stored_blob_sha256=[])},
                 {cached: dict(pin, shared_alphabet_sha256=None)}):
        with pytest.raises(ValueError, match="bad pin"):
            check(pins, cached_blob_sha256=cached)
        with pytest.raises(ValueError, match="stored_blobs"):
            require_stored_blobs(dict(stored_blobs=pins), {cached: pin})
    for pins in ({"0"*64: pin}, {cached: dict(pin, stored_blob_bytes=len(blob)+1)},
                 {cached: dict(pin, shared_alphabet_sha256="0"*64)}):
        with pytest.raises(ValueError, match="stored_blobs"):
            require_stored_blobs(dict(stored_blobs=pins), {cached: pin})
    for digest in (None, [], "invalid"):
        with pytest.raises(ValueError, match="bad pin"):
            check({None: pin, "invalid": pin}, cached_blob_sha256=digest)


def test_minor8_inline_member_uses_the_standalone_digest(tmp_path):
    from tessera.container import parse_head
    from tessera.export import encode_linear
    from tessera.export_serving import grid_for
    from tessera.manifest import ScalePlaneKind
    from prismaquant.pact_checkpoint_files import audit_wires

    weight = torch.randn(16, 256, generator=torch.Generator().manual_seed(6380))
    blob = encode_linear(weight, grid=grid_for("E4M3"), q256=1536, scale_plane=ScalePlaneKind.MX, scale_refit=1).blob
    assert parse_head(blob).schema_minor == 8
    frame = pack_fused([("weight", 16, blob)])
    save_file({"proj.wire_bytes": np.frombuffer(frame, np.uint8)}, tmp_path / "model.safetensors")
    role = dict(role="weight", rows=16, blob_bytes=len(blob), cached_blob_sha256=bytes_sha256hex(blob))
    modules = {"proj": dict(source_module="proj", roles=[role], container_bytes=len(frame))}
    assert audit_wires(tmp_path, modules) == {"proj.wire_bytes": bytes_sha256hex(frame)}
    role["cached_blob_sha256"] = "0"*64
    with pytest.raises(ValueError, match="invalid exported frame"):
        audit_wires(tmp_path, modules)


def test_routed_member_rejects_damage_even_with_a_resealed_frame(tmp_path):
    from tessera.shared_alphabet import SIDECAR_NAME, checkpoint_sidecar
    from prismaquant.pact_checkpoint_files import audit_wires
    from tests.pact_shared_fixtures import shared_unit

    full, stored, key, table = shared_unit(FORMATS[1])
    cached = bytes_sha256hex(full)
    other = bytes([table[0] ^ 1]) + table[1:]
    alternate = bytes_sha256hex(other)
    wire = "experts.0.up_proj.wire"
    sidecar = tmp_path / SIDECAR_NAME

    def audit(blob=stored, *, tables=None, digest=None, ref=key, delta=0, span=0, legacy=False, damage=False):
        raw, record = checkpoint_sidecar(tables or {key: table})
        sidecar.write_bytes(raw if not damage else raw[:-1] + bytes([raw[-1] ^ 1]))
        manifest = dict(shared_alphabets=record, totals=dict(shared_alphabet_bytes=len(raw)))
        frame = pack_fused([("up_proj", 32, blob)])
        save_file({wire: np.frombuffer(frame, np.uint8)}, tmp_path / "model.safetensors")
        pin = dict(stored_blob_bytes=len(blob)+delta, stored_blob_sha256=digest or bytes_sha256hex(blob),
                   shared_alphabet_sha256=ref)
        role = dict(role="up_proj", rows=32, wire=wire, blob_bytes=len(frame)+span,
                    cached_blob_sha256="0"*64 if legacy else cached, **pin)
        module = dict(source_layout="out_first_chunked", roles=[role], container_bytes=len(frame))
        return audit_wires(tmp_path, {"experts": module}, manifest=manifest, stored_blobs=None if legacy else {cached: pin})

    assert audit() == {wire: bytes_sha256hex(pack_fused([("up_proj", 32, stored)]))}
    both = {key: table, alternate: other}
    changed = stored[:-1] + bytes([stored[-1] ^ 1])
    swapped = stored.replace(bytes.fromhex(key), bytes.fromhex(alternate))
    assert swapped != stored
    for data, options in [(changed, dict(digest=bytes_sha256hex(stored))), (stored, dict(digest="0"*64)),
                          (stored, dict(ref=alternate, tables=both)), (swapped, dict(tables=both)),
                          (stored[:8], {}), (stored[:-1], {}), (b"!" + stored[1:], {}), (full, {}),
                          (stored, dict(span=1)), (stored, dict(delta=1)), (stored, dict(legacy=True))]:
        with pytest.raises(ValueError, match="invalid exported frame"):
            audit(data, **options)
    with pytest.raises(ValueError, match="shared_alphabet_sha256"):
        audit(tables={alternate: other})
    with pytest.raises(ValueError, match="unreferenced"):
        audit(tables=both)
    with pytest.raises(ValueError, match="missing or different"):
        audit(damage=True)


def test_shared_alphabets_follow_selected_body_embedding_and_mtp(tmp_path, monkeypatch):
    from tessera.container import parse
    from tessera.fused_frame import parse_fused
    from tessera.shared_alphabet import SIDECAR_NAME, read_shared_tables
    from tests.pact_shared_fixtures import shared_unit
    from prismaquant.pact_checkpoint_files import audit_wires

    monkeypatch.setattr("prismaquant.pact_campaign_roles._tessera_qwen4_mtp_vocab_capable", lambda: True)
    monkeypatch.setattr("prismaquant.pact_campaign_roles._tessera_qwen4_mtp_wires_capable", lambda: True)
    formats = [BF + "_R1024", BF + "_R1536", "BF16"]
    encoded = {fmt: shared_unit(fmt) for fmt in set(FORMATS + tuple(formats[:2]))}
    spec = _make_campaign(tmp_path, monkeypatch, encoded=encoded, embed_format=formats,
                          mtp_residency=True, mtp_wire_format=FORMATS[1])
    root = _package(tmp_path, spec)
    verify_revision_trees(root, spec=tmp_path / "hf.json")
    catalog = _open(root)
    seen = set()
    for name, budget, mtp in (("small", 19, False), ("large", 24, True)):
        choice = catalog.select(gb_bytes(str(budget)), "blackwell", mtp=mtp, vision=mtp)
        out = tmp_path / name
        catalog.materialize(choice, lambda path: root / "catalog" / path, out, acknowledge_engine_args=True)
        mapping = _json(out / WEIGHT_INDEX)["weight_map"]
        doc = _json(out / MANIFEST)
        assert SIDECAR_NAME not in mapping.values()
        keys = set()
        size = 0
        for key, file in mapping.items():
            if key.endswith((".wire", ".wire_bytes")):
                with safe_open(out / file, framework="np") as f:
                    data = f.get_tensor(key).tobytes()
                size += len(data)
                keys.update(parse(m.blob).manifest.shared_alphabet_sha256.hex() for m in parse_fused(data))
        assert read_shared_tables(out / SIDECAR_NAME).keys() == keys
        seen.add(frozenset(keys))
        shared = (out / SIDECAR_NAME).stat().st_size
        assert doc["totals"]["on_disk_bytes"] == size + shared
        assert doc["totals"]["checkpoint_bytes"] == sum(x.stat().st_size for x in out.glob("*.safetensors"))
        modules = {k: dict(v, source_module=k) for k, v in doc["modules"].items()}
        audit_wires(out, modules)
    assert len(seen) == 2 and any(len(keys) < len(catalog.table["alphabet_tables"]) for keys in seen)
    sidecar = root / "main" / SIDECAR_NAME
    sidecar.unlink()
    sidecar.symlink_to(tmp_path / "large" / SIDECAR_NAME)
    with pytest.raises(ValueError):
        verify_revision_trees(root)


def test_hub_package_shipcard_binds_shared_alphabets(tmp_path, monkeypatch):
    from tessera.shared_alphabet import SIDECAR_NAME
    from prismaquant import shipcard
    from tests.pact_shared_fixtures import shared_unit

    encoded = {fmt: shared_unit(fmt) for fmt in FORMATS}
    spec = _make_campaign(tmp_path, monkeypatch, encoded=encoded, pure_text=True)
    spec.update(repo_id="rdtand/fixture", base_model="org/base",
                public_serving_image="ghcr.io/owner/test@" + QWEN4_IMAGE.split("@")[1])
    monkeypatch.setattr("tessera.shared_alphabet.hydrate_shared_alphabet", _reject_hydration)
    root = _package(tmp_path, spec)
    verify_revision_trees(root, spec=tmp_path / "hf.json")
    revision = root / "main"
    sidecar = revision / SIDECAR_NAME
    card = _json(revision / "shipcard.json")
    weights = _json(revision / "weight_content_manifest.json")["files"]
    assert weights[SIDECAR_NAME] == dict(bytes=sidecar.stat().st_size, sha256=file_sha256hex(sidecar))
    assert weights.keys() == {p.name for p in revision.glob("*.safetensors")}
    assert card["artifact_bytes"] == sum(p.stat().st_size for p in revision.glob("*.safetensors"))
    assert shipcard.verify(card, model_dir=revision, required=()) == []


def test_embedding_frontier_packages_each_budget_and_authenticates_raw_bytes(tmp_path, monkeypatch):
    from prismaquant.pact_campaign_report import compare_variant_frontiers

    formats = [BF + "_R1024", BF + "_R1536", "BF16"]
    spec = _make_campaign(tmp_path, monkeypatch, embed_format=formats)
    spec.update(repo_id="rdtand/fixture", base_model="org/base",
                public_serving_image="ghcr.io/owner/test@" + QWEN4_IMAGE.split("@")[1])
    variants = spec["variants"]
    comparison = compare_variant_frontiers(variants, tmp_path)
    plan = _json(tmp_path / "plan.json")
    for point in comparison["variants"]["blackwell"]["cases"]["full"]["pareto_curve"]:
        disk = point["wire_bytes"] + sum(plan["fixed_source_bytes"].values())
        assert point["total_disk_bytes"] == disk
        assert point["whole_model_disk_bpp"] == 8 * disk / plan["total_unique_params"]
        assert point["whole_model_resident_bpp"] == 8 * sum(point["resident_by_rank"]) / plan["total_unique_params"]
        assert point["payload_bpp"] == 8 * point["wire_bytes"] / plan["quantizable_params"]
    _, _, frontier, _ = catalog_frontier(tmp_path, variants["blackwell"])
    assert frontier["independent_python_verified"]
    owner = FIXED.removesuffix(".weight")
    assert {p["assignment"][owner] for p in frontier["points"]} == set(formats)
    root = _package(tmp_path, spec)
    verify_revision_trees(root, spec=tmp_path / "hf.json")
    catalog = _open(root)
    for name, raw_lookup in (("main", False), ("blackwell-max-vl", True)):
        assert _json(root / name / "shipcard.json")["build"]["revision"] == name
        assert (owner in _json(root / name / CONFIG)["quantization_config"]["ignore"]) == raw_lookup
        assert (owner in _json(root / name / MANIFEST)["modules"]) != raw_lookup
    emb = plan["embedding"]
    index = sorted(catalog.table["blocks"]).index(owner)
    for fmt in formats:
        cap = gb_bytes("18") + emb["resident_bytes_by_rank"][fmt][0]
        selected = catalog.select(cap, "blackwell")
        assert selected.resident_bytes == cap and selected.formats[index] == fmt
        assert [s for s in catalog.selected_files(selected) if s.startswith("embed-tokens-")] == [
            f"embed-tokens-{fmt.lower()}.safetensors"]
    raw = root / "catalog" / "embed-tokens-bf16.safetensors"
    with safe_open(raw, framework="pt") as handle:
        assert torch.equal(handle.get_tensor(FIXED), torch.arange(2048 * 256).reshape(2048, 256).bfloat16())
    raw.chmod(0o644)
    with raw.open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"\x00")
    with pytest.raises(ValueError, match="digest|SHA-256|differ|changed"):
        verify_revision_trees(root, spec=tmp_path / "hf.json")


def test_discrete_catalog_packages_a_host_pinned_lookup(tmp_path, monkeypatch, capsys):
    """A discrete plan prices the raw lookup in host RAM. Each revision states its placement (Tessera C10)."""
    import gzip
    import json
    from pathlib import Path
    from prismaquant import pact_campaign_roles as roles
    from prismaquant.activation_operators import HOST_BF16_FORMAT as HOST
    from prismaquant.pact_checkpoint_files import verify_manifest_formats

    owner, host = FIXED.removesuffix(".weight"), 2048 * 256 * 2
    spec = _make_campaign(tmp_path, monkeypatch, embed_format=[BF + "_R1024", BF + "_R1536", "BF16"], unified_memory=False)
    # The pinned producer has C10. Tessera d5fab080 has contract v89 but no C10, so its source refuses the package.
    assert roles.tessera_supports_embed_placement()
    monkeypatch.setattr(roles, "_tessera_embed_placement_capable", lambda: False)
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec, name="v89")
    assert "cannot serve a declared embed_tokens placement" in capsys.readouterr().err
    c10 = json.loads(gzip.decompress((Path(__file__).parent / "fixtures" / "tessera_c10_embed_placement.json.gz")
                                     .read_bytes()))["files"]
    sources = [c10[f"src/tessera/{name}"] for name in ("structure.py", "serving_plan.py", "serving/config.py")]
    monkeypatch.setattr(roles, "_tessera_embed_placement_capable", lambda: roles._parse_embed_placement_sources(*sources))
    _, _, frontier, _ = catalog_frontier(tmp_path, spec["variants"]["blackwell"])
    # The host lookup has 0 CUDA bytes at zero B2; a Tessera lookup survives only on the wire axis.
    assert min(frontier["points"], key=lambda p: (max(p["resident_by_rank"]), p["loss"]))["assignment"][owner] == HOST
    assert all(p["wire_bytes"] > min(q["wire_bytes"] for q in frontier["points"]) for p in frontier["points"]
               if p["assignment"][owner] == HOST)
    root = _package(tmp_path, spec)
    verify_revision_trees(root, spec=tmp_path / "hf.json")
    catalog, recipe = _open(root), _json(root / "catalog" / SERVING)
    shard = "embed-tokens-bf16_host.safetensors"
    record = dict(tensor=FIXED, placement="host_pinned", dtype="bfloat16", rows=2048, cols=256, resident_bytes=0,
                  resident_bytes_by_rank=[0], host_resident_bytes=host, host_resident_bytes_by_rank=[host])
    with safe_open(root / "catalog" / shard, framework="pt") as handle:
        assert torch.equal(handle.get_tensor(FIXED), torch.arange(2048 * 256).reshape(2048, 256).bfloat16())
    for name in ("main", "blackwell-max-vl"):
        quant, manifest = _json(root / name / CONFIG)["quantization_config"], _json(root / name / MANIFEST)
        shards = set(_json(root / name / WEIGHT_INDEX)["weight_map"].values())
        assert quant["embed_placement"] == {owner: "host_pinned"} and owner in quant["ignore"] and owner not in manifest["modules"]
        assert manifest["host_pinned_modules"] == {owner: record} and manifest["totals"]["host_resident_bytes"] == host
        assert shard in shards and manifest["totals"]["passthrough_bytes"] == sum(
            recipe["shards"][s]["passthrough_bytes"] for s in shards if s in recipe["shards"] and s != shard)
    assert "pinned host RAM" in (root / "main" / REVISION_README).read_text()
    cap = catalog.resident["blackwell"][0]
    choice = catalog.select(cap, "blackwell")
    info = catalog.describe(choice)
    assert HOST in choice.formats and (info["embed_host_bytes"], info["host_resident_bytes"]) == (host, info["ple_host_bytes"] + host)
    for target in ("gb10", "sm_121", "m4"):  # every edition's points hold the host lookup
        with pytest.raises(ValueError, match="unified memory"):
            catalog.select(max(map(max, catalog.resident.values())), target)
    assert info["uma_bytes_with_cpu_offload"] == choice.resident_bytes + info["ple_host_bytes"] + host
    row, config = recipe["shards"][shard], recipe["config"]
    for ties in ({}, dict(tie_word_embeddings=True)):  # A host lookup needs an explicitly untied head.
        text = {k: v for k, v in config["text_config"].items() if k != "tie_word_embeddings"} | ties
        with pytest.raises(ValueError, match="tie_word_embeddings"):
            verify_manifest_formats(shard, row, HOST, {}, {k: v for k, v in config.items() if k != "tie_word_embeddings"}
                                    | dict(text_config=text))
    from prismaquant.pact_checkpoint_files import host_bytes_by_world_rank
    from prismaquant.pact_embedding import host_pinned_modules
    world = host_bytes_by_world_rank(host_pinned_modules("model.embed_tokens.weight", [96, 64], 2), 4)
    assert world == [8192, 4096, 8192, 4096] and sum(world) == 24576  # TP2 x EP2 pins two copies; the disk holds 12288 B
    recipe["shards"][shard]["host_pinned"]["host_resident_bytes_by_rank"] = [host - 2, 2]
    _repin_catalog_recipe(root, recipe)
    with pytest.raises(ValueError, match="raw embedding differs"):
        verify_revision_trees(root)


def test_authenticate_frames_checks_plan_tp_embedding_length_on_ep(tmp_path):
    from types import SimpleNamespace
    from prismaquant.pact_campaign_report import _authenticate_frames

    owner = "model.embed_tokens"
    fmt = "TESSERA_E2M1_K2_R896"
    plan = dict(tensor_parallel=1, expert_parallel=2, stacks={"m": {"source": "m", "experts": 2}},
                producer_modules={owner: owner}, runtime_modules={"m": "m", owner: owner},
                source_keys={owner: owner + ".weight"}, fixed_members={},
                embedding=dict(owner=owner, runtime_module=owner, formats=[fmt],
                               resident_bytes_by_rank={fmt: [100]}))
    topology = dict(blocks=[dict(module="m", members=["m.e0"]), dict(module=owner, members=[owner])],
                    fixed_wire_manifest={})
    priced = dict(fixed_frames={}, frames={f"{fmt}/{owner}": dict(lookup_resident=[100, 100])})
    catalog = SimpleNamespace(fixed_formats={}, shards={})
    spec = dict(exports=[])
    def run(tp_bytes):
        recipe = dict(config={}, block_owners={"m": ["m", "m"], owner: [owner, owner]}, fixed_blocks={},
                      shards={"emb.safetensors": dict(modules={owner: dict(resident_bytes_by_rank=tp_bytes)},
                                                      tensors=[owner + ".wire"])})
        _authenticate_frames(spec, tmp_path, catalog, recipe, priced, plan, topology, {(owner, fmt): "emb.safetensors"})
    for bad in ([100, 100, 999], [100, 100], [99]):
        with pytest.raises(ValueError, match="embedding shard rank bytes differ"):
            run(bad)
    # Exact physical TP vector passes the rank-byte check and proceeds to export lookup.
    with pytest.raises(ValueError, match="missing embedding export in the spec"):
        run([100])


def test_fixed_embedding_floor_expands_tp_vector_across_ep_world(tmp_path):
    from prismaquant.pact_campaign_io import write as write_pin
    from prismaquant.pact_campaign_package import _check_fixed_embedding_floor

    seq = 0
    def make_priced(world, values):
        nonlocal seq
        seq += 1
        stock = [(f"rank{r}/stock" if r else "stock", "model.embed_tokens") for r in range(world)]
        receipt = dict(scope=dict(tensor_parallel=world), resident_inventory=[
            dict(rank=r, byte_count=v, owners=[dict(operator=op, module=mod)])
            for r, (v, (op, mod)) in enumerate(zip(values, stock, strict=True))])
        ref = write_pin(tmp_path, f"receipt-{seq}.json", codec.encoded(receipt))
        return dict(input_directory=str(tmp_path), inputs=dict(receipt=ref), stock=stock)
    for tp, ep, stacks, tp_vec, world_vec in (
        (1, 1, {}, [100], [100]),
        (2, 2, {}, [100, 120], [100, 120]),
        (1, 2, {"m": {"experts": 2}}, [100], [100, 100]),
        (2, 2, {"m": {"experts": 2}}, [100, 120], [100, 120, 100, 120]),
    ):
        plan = dict(tensor_parallel=tp, expert_parallel=ep, stacks=stacks)
        emb = dict(format="TESSERA_E2M1_K2_R896", runtime_module="model.embed_tokens", resident_bytes_by_rank=tp_vec)
        priced = make_priced(len(world_vec), world_vec)
        _check_fixed_embedding_floor(plan, emb, priced, [v + 64 for v in world_vec])
        with pytest.raises(ValueError, match="Stage 2 fixed floor embedding resident bytes"):
            _check_fixed_embedding_floor(plan, emb, priced, [v - 1 for v in world_vec])
    # Surplus TP entry and unexpanded world measurement both fail closed.
    plan = dict(tensor_parallel=1, expert_parallel=2, stacks={"m": {"experts": 2}})
    with pytest.raises(ValueError, match="Stage 2 fixed floor embedding resident bytes"):
        _check_fixed_embedding_floor(plan, dict(format="F", runtime_module="model.embed_tokens",
                                                resident_bytes_by_rank=[100, 100]), make_priced(2, [100, 100]), [200, 200])
    with pytest.raises(ValueError, match="Stage 2 fixed floor embedding resident bytes"):
        _check_fixed_embedding_floor(plan, dict(format="F", runtime_module="model.embed_tokens",
                                                resident_bytes_by_rank=[100]), make_priced(1, [100]), [200, 200])


def test_standalone_verify_revision_trees_refuses_size_mode_merged_export(tmp_path, monkeypatch):
    spec = _make_campaign(tmp_path, monkeypatch, pure_text=True)
    spec.update(repo_id="rdtand/fixture", base_model="org/base",
                public_serving_image="ghcr.io/owner/test@" + QWEN4_IMAGE.split("@")[1])
    root = _package(tmp_path, spec)
    spec_path = tmp_path / "hf.json"
    verify_revision_trees(root, spec=spec_path)
    doc = _json(spec_path)
    arm = doc["exports"][0]
    manifest_path = tmp_path / arm["checkpoint"] / MANIFEST
    manifest = _json(manifest_path)
    manifest["export_identity"] = dict(options=dict(verify_digests=False))
    manifest["merged_from"] = [dict(index=0, path="part-0", output_sizes={"model.safetensors": 7})]
    manifest_path.write_bytes(codec.encoded(manifest))
    binding_path = tmp_path / arm["binding"]["path"]
    binding = _json(binding_path)
    binding["manifest_sha256"] = file_sha256hex(manifest_path)
    binding["files"] = {"part-00000-model.safetensors": 7}
    arm["binding"] = _replace(tmp_path, arm["binding"]["path"], binding)
    spec_path.write_bytes(codec.encoded(doc))
    with pytest.raises(ValueError, match="digest-sealed"):
        verify_revision_trees(root, spec=spec_path)


def test_declared_device_placement_is_gated_preserved_and_materialized(tmp_path, monkeypatch, capsys):
    """P0 regression: a neutral BF16 catalog exported with explicit device placement refuses v89 and preserves device under C10."""
    import gzip
    import json
    from pathlib import Path
    from prismaquant import pact_campaign_roles as roles

    owner = FIXED.removesuffix(".weight")
    spec = _make_campaign(tmp_path, monkeypatch, embed_format=[BF + "_R1024", BF + "_R1536", "BF16"])
    # Mark every raw BF16 export arm with explicit embed_placement={owner: "device"} (C10 discrete export).
    marked = 0
    for arm in spec["exports"]:
        ckpt = tmp_path / arm["checkpoint"]
        manifest = _json(ckpt / MANIFEST)
        if owner in manifest["modules"]:
            continue
        cfg_path = ckpt / CONFIG
        cfg = _json(cfg_path)
        cfg["quantization_config"]["embed_placement"] = {owner: "device"}
        cfg_path.write_bytes(codec.encoded(cfg))
        binding = _json(tmp_path / arm["binding"]["path"])
        binding["config_sha256"] = file_sha256hex(cfg_path)
        arm["binding"] = _replace(tmp_path, arm["binding"]["path"], binding)
        marked += 1
    assert marked >= 1
    # A producer without C10 cannot serve explicit device placement (it would auto-offload on discrete GPUs).
    assert roles.tessera_supports_embed_placement()
    monkeypatch.setattr(roles, "_tessera_embed_placement_capable", lambda: False)
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec, name="v89-device")
    assert "cannot serve a declared embed_tokens placement" in capsys.readouterr().err
    # Under C10 capability, explicit device placement survives packaging, verification and materialization.
    c10 = json.loads(gzip.decompress((Path(__file__).parent / "fixtures" / "tessera_c10_embed_placement.json.gz")
                                     .read_bytes()))["files"]
    sources = [c10[f"src/tessera/{name}"] for name in ("structure.py", "serving_plan.py", "serving/config.py")]
    monkeypatch.setattr(roles, "_tessera_embed_placement_capable", lambda: roles._parse_embed_placement_sources(*sources))
    root = _package(tmp_path, spec, name="c10-device")
    verify_revision_trees(root, spec=tmp_path / "c10-device.json")
    recipe = _json(root / "catalog" / SERVING)
    assert recipe["shards"]["embed-tokens-bf16.safetensors"]["embed_placement"] == "device"
    assert "embed_placement" not in _json(root / "main" / CONFIG)["quantization_config"]
    quant = _json(root / "blackwell-max-vl" / CONFIG)["quantization_config"]
    assert quant["embed_placement"] == {owner: "device"} and owner in quant["ignore"]
    # Tampering device placement off the recipe fails priced_frames verification.
    del recipe["shards"]["embed-tokens-bf16.safetensors"]["embed_placement"]
    _repin_catalog_recipe(root, recipe)
    with pytest.raises(ValueError, match="verified frame identities differ"):
        verify_revision_trees(root)


@pytest.mark.parametrize("menu,carry", [
    (("TESSERA_MCW1_K5_R768", "TESSERA_MCW1_K7_R1024"), ([2048], [4096])),
    (("TESSERA_MCW1_K8_1_S1_NC", "TESSERA_MCW1_K5_NC"), ([0], [0])),  # the two-band unit is the smaller one
])
def test_mcw1_catalog_packages_encoded_carries_and_v89_refuses(tmp_path, monkeypatch, capsys, menu, carry):
    """A unified memory catalog packages MCW1 lookups at their encoded carry bytes (Tessera C11). Contract v89 refuses it.
    Release sharing orders the lookups by their priced bytes. A changed carry or rank size in the recipe fails closed."""
    import tessera.serving.scheme as scheme_module
    from prismaquant import pact_campaign_roles as roles
    from prismaquant.pact_embedding import has_variable_resident_bytes, lookup_bytes

    owner, shape, small, large = FIXED.removesuffix(".weight"), [2048, 256], *menu
    carry = dict(zip(menu, carry))  # the Stage 1 carries, not the Stage 0 rate targets
    spec = _make_campaign(tmp_path, monkeypatch, embed_format=[small, large, "BF16"], unified_memory=True, mcw1_carry=carry)
    plan = _json(tmp_path / "plan.json")
    exact = {fmt: lookup_bytes(fmt, shape, 1, carry_blob_bytes_by_rank=c) for fmt, c in carry.items()}
    assert all((exact[fmt] != plan["embedding"]["resident_bytes_by_rank"][fmt]) == has_variable_resident_bytes(fmt)
               for fmt in menu) and exact[small][0] < exact[large][0]
    assert roles.tessera_supports_mcw1_embedding()  # A producer without C11 refuses the package.
    monkeypatch.setattr(roles, "_tessera_mcw1_embedding_capable", lambda: False)
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec, name="v89")
    assert "cannot serve an MCW1 embed_tokens body" in capsys.readouterr().err
    validate = scheme_module.validate_tessera_scheme

    def c11_validate(scheme, name, **kwargs):  # Tessera C11 owns the MCW1 scheme; v89 checks every other one
        if scheme.get("family") == "TESSERA_MCW1":
            assert scheme["body"] == "MCW1" and not {"grid", "q256", "target_bpw", "alpha"} & scheme.keys()
            return dict(scheme, activation_contract="bf16_unquantized")
        return validate(scheme, name, **kwargs)
    monkeypatch.setattr(roles, "_tessera_mcw1_embedding_capable", lambda: True)
    monkeypatch.setattr(scheme_module, "validate_tessera_scheme", c11_validate)
    prices, schedule, frontier, _ = catalog_frontier(tmp_path, spec["variants"]["blackwell"])
    assert {p["assignment"][owner] for p in frontier["points"]} == {*menu, "BF16"}
    # Release sharing keys each MCW1 lookup by its priced bytes: larger budgets never take a smaller body.
    from prismaquant.pact_release_schedule import share_releases
    policy = dict(budgets=[dict(name=f"b{i}", resident_bytes=gb_bytes("18") + exact[fmt][0]) for i, fmt in enumerate(menu)])
    report = share_releases(policy, schedule, _json(tmp_path / "wires.json")["catalog"], plan,
                            members=prices["members"], frames=prices["frames"])
    assert [r["formats"][owner] for r in report["independent"]["releases"]] == list(menu)
    root = _package(tmp_path, spec)
    verify_revision_trees(root, spec=tmp_path / "hf.json")
    catalog, recipe = _open(root), _json(root / "catalog" / SERVING)
    index = sorted(catalog.table["blocks"]).index(owner)
    for fmt in menu:
        module, = recipe["shards"][f"embed-tokens-{fmt.lower()}.safetensors"]["modules"].values()
        assert module["resident_bytes_by_rank"] == exact[fmt] and module.get("carry_blob_bytes_by_rank", [0]) == carry[fmt]
        selected = catalog.select(gb_bytes("18") + exact[fmt][0], "blackwell")
        assert selected.formats[index] == fmt and selected.resident_bytes == gb_bytes("18") + exact[fmt][0]
    # WIRE.md D6 in a catalog: no MCW1 body in a mixed, fixed or MTP frame or on a decoder block, and an untied head.
    from copy import deepcopy
    from prismaquant.pact_checkpoint_files import verify_manifest_formats
    index, table = _json(root / "catalog" / INDEX), _json(root / "catalog" / SENSITIVITY)

    def reopened(change):
        doc = deepcopy(table)
        change(doc)
        raw = codec.encoded(doc)
        return CheckpointCatalog(codec.encoded(dict(index, sensitivity_sha256=bytes_sha256hex(raw))), raw)
    base_shard = next(s for s in catalog.components["base"]["shards"] if not s.startswith("embed-tokens-"))
    edits = [(lambda d: d.update(formats=sorted(d["formats"] + ["a" * 64]), mixed_formats={"a" * 64: large}), "no mixed block"),
             (lambda d: d["fixed_formats"].update({base_shard: large}), "input embedding format only"),
             (lambda d: d["blocks"].update({"model.layers.0.mlp.down_proj": [
                 row for row in d["blocks"].pop(owner) if d["formats"][row[0]] == large]}), "only an input embedding choice")]
    edits += [(lambda d, s=s: d["fixed_formats"].update({s: large}), "input embedding format only")
              for s in catalog.components["mtp"]["shards"][:1]]
    for change, reason in edits:
        with pytest.raises(ValueError, match=reason):
            reopened(change)
    row, config = recipe["shards"][f"embed-tokens-{large.lower()}.safetensors"], recipe["config"]
    for ties in ({}, dict(tie_word_embeddings=True)):
        text = {k: v for k, v in config["text_config"].items() if k != "tie_word_embeddings"} | ties
        with pytest.raises(ValueError, match="tie_word_embeddings"):
            verify_manifest_formats("embed", row, large, {}, {k: v for k, v in config.items() if k != "tie_word_embeddings"}
                                    | dict(text_config=text))
    # The recipe states the same bytes as the encoded unit: a carry that the tile headers do not hold, or a rank size,
    # fails closed even when the manifest stays self-consistent.
    shard = f"embed-tokens-{large.lower()}.safetensors"
    changes = [dict(resident_bytes_by_rank=[exact[large][0] + 1])]
    if has_variable_resident_bytes(large):
        moved = [carry[large][0] + 8]
        whole, = lookup_bytes(large, shape, 1, carry_blob_bytes_by_rank=moved)
        changes.append(dict(carry_blob_bytes_by_rank=moved, resident_bytes_by_rank=[whole], resident_bytes_resident_mode=whole))
    for change in changes:
        changed = _json(root / "catalog" / SERVING)
        (name, module), = changed["shards"][shard]["modules"].items()
        module.update(change)
        _repin_catalog_recipe(root, changed)
        with pytest.raises(ValueError, match="differ"):
            verify_revision_trees(root)
        _repin_catalog_recipe(root, recipe)


def test_mcw1_frame_audit_reads_each_rank_carry_from_the_unit():
    """TP2: the frame audit parses the MCW1 v1.4 unit. Moving carry bytes between ranks keeps the total and the manifest
    self-consistent, and fails closed against the tile headers. A broken header, guard or padding also fails closed."""
    from prismaquant.pact_checkpoint_files import restored_members
    from prismaquant.pact_embedding import lookup_bytes
    from tests.pact_v2_fixtures import mcw1_unit

    fmt, shape, owner = "TESSERA_MCW1_K7_R1024", [96, 256], FIXED.removesuffix(".weight")
    blob = mcw1_unit(96, 256, 1, 7, carried_rows=[0, 1, 64])  # rank 0 holds rows 0..63 and rank 1 rows 64..95
    frame = pack_fused([("embed_tokens", 96, blob)])

    def module(carry):
        whole, = lookup_bytes(fmt, shape, 1, carry_blob_bytes_by_rank=[sum(carry)])
        return dict(family="TESSERA_MCW1", structure="embedding_gather", body="MCW1", tp_axis="column", kind=1, k_hot=7,
                    k_cold=7, split_row=0, target_bpw=4.0, rows=96, cols=256, container_bytes=len(frame),
                    carry_blob_bytes_by_rank=carry, resident_bytes_resident_mode=whole,
                    resident_bytes_by_rank=lookup_bytes(fmt, shape, 2, carry_blob_bytes_by_rank=carry), source_module=owner,
                    roles=[dict(tensor=FIXED, role="embed_tokens", rows=96, cols=256, blob_bytes=len(blob))])

    def audit(info, data=frame):
        return list(restored_members(data, info, info["roles"], None, "frame differs"))
    assert audit(module([16, 8])) == [blob]
    for carry in ([24, 0], [8, 16]):  # the same 24 bytes, moved between the two ranks
        with pytest.raises(ValueError, match="frame differs"):
            audit(module(carry))
    for offset, value in ((0, b"MCW2"), (8, b"\x05"), (255, b"\x01"), (len(blob) - 1, b"\x01")):
        bad = bytearray(blob)
        bad[offset:offset + len(value)] = value
        with pytest.raises(ValueError):
            audit(module([16, 8]), pack_fused([("embed_tokens", 96, bytes(bad))]))


def test_mcw1_scheme_forbids_rate_fields_and_requires_manifest_rate():
    """P1-10 regression: C11 writes target_bpw/alpha to manifest/role only and forbids them in config_groups.scheme."""
    from prismaquant.pact_checkpoint_files import _require_mcw1_scheme

    owner = FIXED.removesuffix(".weight")
    for fmt, carry in (("TESSERA_MCW1_K7_R1024", [16]), ("TESSERA_MCW1_K6_NC", [0])):
        _, scheme, module, _ = _mcw1_module(fmt, [64, 256], carry)
        _require_mcw1_scheme(owner, module, scheme, head=False)
        _require_mcw1_scheme(owner, module, dict(scheme, activation_contract="bf16_unquantized"), head=False)
        for bad_scheme in (dict(scheme, target_bpw=4.0), dict(scheme, alpha=1.0), dict(scheme, grid="BF16"),
                           dict(scheme, q256=1024), dict(scheme, unknown=1), dict(scheme, roles=[["lm_head", 64]])):
            with pytest.raises(ValueError, match="MCW1 scheme differs"):
                _require_mcw1_scheme(owner, module, bad_scheme, head=False)
        with pytest.raises(ValueError, match="MCW1 scheme differs"):
            _require_mcw1_scheme(owner, module, scheme, head=True)
        stripped = {k: v for k, v in module.items() if k not in ("target_bpw", "alpha")}
        stripped["roles"] = [{k: v for k, v in module["roles"][0].items() if k not in ("target_bpw", "alpha")}]
        with pytest.raises(ValueError):
            _require_mcw1_scheme(owner, stripped, scheme, head=False)


def test_mcw1_tp2_release_sharing_handles_asymmetric_two_band_rank_order():
    """P1-9 regression: TP2 lexicographical rank order accepts asymmetric two-band kind 0 menus whose sum reverses."""
    from prismaquant.pact_embedding import lookup_bytes
    from prismaquant.pact_release_schedule import share_releases

    owner, shape = FIXED.removesuffix(".weight"), [128, 256]
    uniform, two_band = "TESSERA_MCW1_K5_NC", "TESSERA_MCW1_K8_3_S40_NC"
    r_uni, r_band = lookup_bytes(uniform, shape, 2), lookup_bytes(two_band, shape, 2)
    assert (r_uni, r_band) == ([5264, 5264], [6416, 3216]) and sum(r_uni) > sum(r_band)
    plan = dict(embedding=dict(owner=owner), fixed_source_bytes={})
    schedule = dict(scope_digest="a" * 64, fixed_resident=[0, 0], fixed_wire=0, blocks=[[
        dict(assignment={owner: uniform}, time_source="embedding_lookup_v1", resident_bytes=r_uni, wire_bytes=100, loss=1),
        dict(assignment={owner: two_band}, time_source="embedding_lookup_v1", resident_bytes=r_band, wire_bytes=90, loss=2),
    ]])
    catalog = {fmt: {owner: dict(blob_sha256=(d := bytes_sha256hex(fmt.encode())), source_wire_sha256=d, blob_bytes=90)}
               for fmt in (uniform, two_band)}
    for order in ("total", "family"):
        policy = dict(order=order, budgets=[dict(name="b0", resident_by_rank=[6416, 5264]),
                                            dict(name="b1", resident_by_rank=[6416, 5264])])
        report = share_releases(policy, schedule, catalog, plan, members={owner: [owner]}, frames={})
        assert len(report["independent"]["releases"]) == 2


def _d12_mcw1_wire(monkeypatch):
    """Tessera D12 (RobTand/tessera#3181, merged at de70cf9d617b) as published: the stdlib MCW1 v1.4 container.

    Its dataclasses read their module while it executes, so the module is in ``sys.modules`` only then."""
    import gzip
    import json
    import types
    from pathlib import Path

    doc = json.loads(gzip.decompress((Path(__file__).parent / "fixtures" / "tessera_d12_mcw1_wire.json.gz").read_bytes()))
    source = doc["files"]["src/tessera/mcw1_wire.py"]
    assert bytes_sha256hex(source.encode()) == doc["sha256"]
    module = types.ModuleType("tessera.mcw1_wire")
    module.__package__ = "tessera"
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, module.__name__, module)
        exec(compile(source, "tessera/mcw1_wire.py", "exec"), module.__dict__)
    return module


@pytest.mark.parametrize("fmt,shape,carried", [
    ("TESSERA_MCW1_K7_R1024", (96, 256), (0, 1, 64)),
    ("TESSERA_MCW1_K5_NC", (96, 256), ()),
    ("TESSERA_MCW1_K8_3_S40_R896", (96, 256), (0, 39, 40, 63, 64, 95)),  # the TP2 and TP4 shards straddle row 40
    ("TESSERA_MCW1_K1_2_S70_NC_A320", (96, 2056), ()),  # two tiles in each row
])
def test_mcw1_units_parse_and_price_as_merged_d12_does(monkeypatch, fmt, shape, carried):
    """The fixture units, the v89 fallback parser and PrismaQuant's rank pricing agree with merged D12 at TP 1, 2 and 4.
    Each layout tamper fails closed in both parsers, and the frame audit runs on the D12 parser."""
    import sys
    from tessera.vocab_geometry import embedding_partition
    from prismaquant.pact_checkpoint_files import restored_members
    from prismaquant.pact_embedding import _mcw1_unit_fallback, lookup_bytes, mcw1_unit_rank_bytes, parse_mcw1_format
    from tests.pact_v2_fixtures import mcw1_unit

    d12, spec, (rows, cols) = _d12_mcw1_wire(monkeypatch), parse_mcw1_format(fmt), shape
    unit = mcw1_unit(rows, cols, spec.kind, spec.k_hot, spec.k_cold, spec.split_row, carried)
    h = d12.parse_mcw1(unit).header  # D12 accepts each byte of the fixture unit, carry segments included
    assert _mcw1_unit_fallback(unit)[:6] == (h.N, h.D, h.kind, h.k_hot, h.k_cold, h.split_row) == (
        rows, cols, spec.kind, spec.k_hot, spec.k_cold, spec.split_row)
    for tp in (1, 2, 4):
        fallback = mcw1_unit_rank_bytes(unit, tp)
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "tessera.mcw1_wire", d12)
            assert mcw1_unit_rank_bytes(unit, tp) == fallback  # the D12 branch, cross-checked by its slicer
        carry = fallback[1]
        assert lookup_bytes(fmt, list(shape), tp, carry_blob_bytes_by_rank=carry if spec.kind else None) == [
            d12.mcw1_slice_resident_bytes(unit, *embedding_partition(rows, tp, r)[1:]) for r in range(tp)]
    offsets = d12.parse_mcw1(unit).header
    tampers = [(0, b"MCW2"), (8, b"\x05"), (255, b"\x01"), (offsets.labels_offset + offsets.labels_nbytes - 1, b"\x01"),
               (len(unit) - 1, b"\x01")]
    if spec.kind:
        tampers.append((offsets.hdr_offset + 4, b"\xff\xff\xff\x7f"))  # a tile header beyond the carry payload
    for offset, value in tampers:
        bad = bytearray(unit)
        bad[offset:offset + len(value)] = value
        with pytest.raises(Exception):
            d12.parse_mcw1(bytes(bad))
        with pytest.raises(ValueError):
            _mcw1_unit_fallback(bytes(bad))
    # The frame audit reads the carries of each rank through D12 when Tessera provides it.
    whole, = lookup_bytes(fmt, list(shape), 1, carry_blob_bytes_by_rank=mcw1_unit_rank_bytes(unit, 1)[1] if spec.kind else None)
    carry = mcw1_unit_rank_bytes(unit, 2)[1]
    module = dict(family="TESSERA_MCW1", structure="embedding_gather", body="MCW1", tp_axis="column", kind=spec.kind,
                  k_hot=spec.k_hot, k_cold=spec.k_cold, split_row=spec.split_row, **spec.rate(), rows=rows, cols=cols,
                  resident_bytes_resident_mode=whole, source_module=FIXED.removesuffix(".weight"),
                  resident_bytes_by_rank=lookup_bytes(fmt, list(shape), 2, carry_blob_bytes_by_rank=carry if spec.kind else None),
                  roles=[dict(tensor=FIXED, role="embed_tokens", rows=rows, cols=cols, blob_bytes=len(unit))],
                  **({"carry_blob_bytes_by_rank": carry} if spec.kind else {}))
    frame = pack_fused([("embed_tokens", rows, unit)])
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "tessera.mcw1_wire", d12)
        assert [bytes(b) for b in restored_members(frame, module, module["roles"], None, "frame differs")] == [unit]
