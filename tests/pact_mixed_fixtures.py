"""Shared CPU measurements for dense and routed campaign price tests."""
from fractions import Fraction

from tessera.fused_frame import pack_fused
from tessera.metadata import FP8_T2, NVFP4_T2
from tessera.regdirect_launch import REGDIRECT_T2_PAIR
from tessera.serving.dispatch_spec import ROUTED_WINDOW_NVFP4_T2, routed_class_launch_pair

from prismaquant.commingling_receipt import ComminglingReceipt, ComminglingScope
from prismaquant.pact_v2_block import OperatorUse
from prismaquant.pact_v2_schedule_builder import assemble_commingling_receipt
from tests.pact_v2_fixtures import BF, D, FP4, FP8, census_row, op_row, pin, receipt_fixture


def do_export(root, module, choices, *, routed, **settings):
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    from prismaquant.pact_campaign_io import write
    from prismaquant.pact_campaign_plan import export_plan, format_entry

    def save(name, doc):
        return write(root, name, codec.encoded(doc))
    fmts = set(choices.values())
    units = {m: dict(tensor=m+".weight", cols=256) for m in choices}
    block = dict(module=module, members=list(choices), candidate_formats=[[f, f] for f in sorted(fmts)])
    topo = dict(blocks=[block], fixed_wire_manifest={})
    topology = save("topology", topo)
    plan = dict(topology_sha256=topology["sha256"], format_entries={f: format_entry(f) for f in fmts},
                passthrough={}, fixed_entries={}, shared_files={}, fixed_members={}, **settings,
                producer_modules={} if routed else {module: module}, runtime_modules={module: module},
                source_keys={} if routed else {m: u["tensor"] for m, u in units.items()},
                expert_units=units if routed else {}, stacks={module: dict(source=module,
                    source_layout="unpacked_per_expert")} if routed else {})
    export_plan(dict(topology=topology, plan_inputs=save("plan", plan), assignment=save("choices", choices)), root, root)
    return plan, topo, codec_json(root / "plan.json")


def codec_json(path):
    from prismaquant.pact_campaign_io import campaign_json
    return campaign_json(path.read_bytes())


def trial(lane, q, ticks):
    return dict(stratum="corner", q=q, lane=lane, observed_interval_ticks=[ticks]*2, aa_band_ticks=0, aa_evidence="trials")


def controls(lane, pairs):
    return [dict(rung=q, delta_ticks=t, lane=lane) for q,t in pairs]


def setup_scope(root, module, roles, rungs, *, family=BF, contract=None, lane=("native", "decoder"), experts=0):
    raw = receipt_fixture(root)
    scope = raw["scope"]
    from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin
    runtime = load_tessera_serving_runtime_pin()
    scope.update(tessera_commit=runtime.commit, contract_sha256=runtime.contract_sha256)
    scope.update(phases={D: scope["phases"][D]}, fixed_launches={D: []}, tessera_e4m3_decode_once="0",
                 required_fused_strata=["corner"])
    if experts:
        scope.update(structure="routed_moe", routing_histogram={f"0/{e}": e+1 for e in range(experts)},
                     routing_trace_sha256="2"*64)
    for q in rungs:
        op = op_row(family, module, roles, (q,)*len(roles))
        op.update(columns=2048 if experts == 256 else 256, launches={D: lane}, activation_contract=contract)
        intermediate = 512 if experts == 256 else 256
        op["role_rows"] = [(op["columns"] if r.endswith("down_proj") else intermediate) for r in roles]
        op["structure"] = scope["structure"]
        scope["operators"][f"{q}/{module}"] = op
    raw.pop("schema")
    raw.update(inventory_basis="resident_tensors", ticks_per_ms=1, checkpoint_rows=[dict(phase=D, active_set=[family],
        observation=dict(mean_ms=0, ci95_ms=[0,0], matched_aa_q95_ms=0, evidence="trials", aa_evidence="trials"))])
    return raw


def seal(root, raw):
    scope = raw["scope"]
    rows = raw["resident_inventory"]
    census = pin(root, "census", dict(scope_sha256=ComminglingScope.parse(scope).digest(),
        modules={k:v["modules"] for k,v in scope["operators"].items()},
        backings=[{k:v for k,v in row.items() if k != "evidence"} for row in rows]))
    raw["evidence"]["resident_tensors"] = dict(path=census.path.name, byte_count=census.path.stat().st_size, sha256=census.sha256)
    built = assemble_commingling_receipt(**raw)
    return ComminglingReceipt.parse(built.receipt, expected_scope=scope, directory=root), pin(root, "receipt", built.receipt)


def backing(key, module, name, size):
    return dict(census_row(0, f"{key}/{name}", size, [(key,module,name)]), evidence="resident_tensors")


def routed_catalog_and_times(receipt, uses, blobs):
    use, = uses
    op = receipt.scope.operators[use.operator]
    fmts = [op.candidate(q) for q in (768, 1024)]
    frames = {(use.module, fmt): sum(len(pack_fused([(m.rsplit(".", 1)[-1], 256, bytes(blobs[m, fmt]))]))
                                     for m in use.members) for fmt in fmts}
    times = {(D, use.operator): 100, (D, f"1024/{use.module}"): 101}
    return frames, times


def routed_size(family, profiles):
    """Count the native storage from each expert's two projection rates."""
    from hashlib import sha256
    from tessera.export_serving import routed_stack_resident_bytes
    from tessera.metadata import REGDIRECT_LIBRARY, TESSERA_BF16, TESSERA_FP8, TESSERA_NVFP4

    experts = len(profiles)
    contract = {BF: None, FP8: FP8_T2, FP4: NVFP4_T2}[family]
    projections = ("gate_proj", "up_proj", "down_proj")
    hidden, intermediate = (2048, 512) if experts == 256 else (256, 256)
    native_family = {FP8:TESSERA_FP8, FP4:TESSERA_NVFP4, BF:TESSERA_BF16}[family]
    # All fixture projections share one L14 table per family.
    table_sha256 = sha256(bytes((1 << 14) * (2 if family == BF else 1))).hexdigest()
    layouts = []
    for e,(g,d) in enumerate(profiles):
        for proj in projections:
            down = proj == "down_proj"
            cols = intermediate if down else hidden
            rate = (d if down else g) // (128 if family == FP4 else 256)
            layouts.append(dict(expert=e,group="w2" if down else "w13",projection=proj,rows=hidden if down else intermediate,
                                cols=cols,rates=(rate,)*cols,window_bits=14,table_sha256=table_sha256))
    from tessera.expert_classes import build_expert_metadata
    classes = build_expert_metadata(dict(w13=[[g,g] for g,d in profiles],w2=[[d] for g,d in profiles]))
    return sum(routed_stack_resident_bytes(native_family,experts,layouts,expert_classes=classes["expert_classes"],
                                           native_library={BF: "value", FP8: REGDIRECT_LIBRARY, FP4: None}[family],
                                           activation_contract=contract))


def routed_case(root, family, experts, multiclass, *, lfm=False, scale_groups=None):
    module = "model.layers.0.feed_forward.experts" if lfm else "model.layers.0.mlp.experts"
    projections = ("w1","w3","w2") if lfm else ("gate_proj","up_proj","down_proj")
    roles = tuple(f"{module}.{e}.{p}" for e in range(experts) for p in projections)
    qs = (768,1024)
    contract = {BF: None, FP8: FP8_T2, FP4: NVFP4_T2}[family]
    uniform = {BF: routed_class_launch_pair("value",uniform=True), FP8: REGDIRECT_T2_PAIR, FP4: ROUTED_WINDOW_NVFP4_T2}[family]
    lane = routed_class_launch_pair("value") if family == BF and multiclass else uniform
    raw = setup_scope(root, module, roles, qs, family=family, contract=contract, lane=uniform, experts=experts)
    uses = (OperatorUse(f"768/{module}",module,roles),)
    bounds = (2,2) if multiclass else (1,1)
    hist = tuple(range(1,experts+1))
    pairs = [(1024,768)]*experts
    if multiclass:
        pairs[0] = (768,768)
    delta = round(Fraction(3*sum(n for n,(g,_) in zip(hist,pairs) if g==1024),sum(hist)))
    raw["fused_models"] = [dict(kind="routed_class_additive_v1", operator=uses[0].operator, phase=D, lane=lane,
        predicate="executed_lane_and_routed_classes_v1", reference_q256=768, reference_ticks=100, covered_w13_rungs=qs,
        covered_w2_rungs=qs, class_count_bounds=bounds, routing_histogram=hist, w13_deltas=controls(lane,[(768,0),(1024,3)]),
        w2_deltas=controls(lane,[(768,0),(1024,-2)]), class_overhead_ticks=controls(lane, [(bounds[0], 5 if multiclass else 0)]),
        held_out=[trial(lane,[q for pair in pairs for q in pair],100+delta+(5 if multiclass else 0))], evidence="trials")]
    from tests.pact_timing_fixtures import held_out_capture, pin_timing_capture, routed_control_capture
    # A multi-class control names its expert tuple: its ticks include that tuple's projection delta.
    control = [(768,768)] + [(768,1024)]*(experts-1)
    projection = round(Fraction(-2*sum(hist[1:]),sum(hist)))
    k = ("class_count",2,100+projection+5,dict(q=[q for pair in control for q in pair])) if multiclass else ("class_count",1,100)
    capture = routed_control_capture(uses[0].operator,D,lane,768,100, [
        ("w13",768,100),("w13",1024,103),("w2",768,100),("w2",1024,98),k])
    model = raw["fused_models"][0]
    label = "routed-"+str(bounds[0])
    model["evidence"] = model["held_out"][0]["aa_evidence"] = label
    pin_timing_capture(root, raw, label, dict(routed_controls=[capture], held_out=[held_out_capture(model)]))
    def size(profiles):
        return routed_size(family, profiles)
    raw["resident_inventory"] = [backing(f"{q}/{module}",module,"stack",size([(q,q)]*experts)) for q in qs]
    if contract != FP8_T2:
        from hashlib import sha256
        table = bytes((1 << 14) * (2 if family == BF else 1))
        path = root / "served-table"
        path.write_bytes(table)
        for q in qs:
            for i in range(len(roles)):
                label = f"served_table.0.{module}.{family}.{contract or 'bf16_unquantized'}.{i}.{q}"
                raw["evidence"][label] = dict(path=path.name, byte_count=len(table), sha256=sha256(table).hexdigest())
    if scale_groups:
        for row, q, k in zip(raw["resident_inventory"], qs, scale_groups, strict=True):
            raw["scope"]["operators"][f"{q}/{module}"]["reference_scale_group_k"] = [k]*len(roles)
            delta = 256*256 // k - 1024 if family == FP8 else 256*256 // (2*k) - 2048
            row["byte_count"] += len(roles) * delta
            for name in list(raw["evidence"]):
                if name.startswith("served_table.") and name.endswith(f".{q}"):
                    raw["evidence"][f"{name}_S{k}"] = raw["evidence"].pop(name)
    receipt, ref = seal(root, raw)
    formats = {q: receipt.scope.operators[f"{q}/{module}"].formats[0] for q in qs}
    losses = {r: {formats[q]: (i%7+1 if q == 768 else 0) for q in qs} for i,r in enumerate(roles)}
    blobs = {(r,formats[q]): q//256 for r in roles for q in qs}
    return receipt, ref, uses, losses, blobs, size


def dense_case(root, roles=("gate", "up"), module=None, *, capture_roles=None):
    module = module or ("qkv_proj" if len(roles) == 3 else "gate_up_proj")
    qs = (1024, 1088)
    raw = setup_scope(root, module, roles, qs)
    if capture_roles:
        for op in raw["scope"]["operators"].values():
            op["role_order"] = list(capture_roles)
    uses = (OperatorUse(f"1024/{module}", module, roles),)
    lane = raw["scope"]["operators"][uses[0].operator]["launches"][D]
    deltas = [controls(lane, [(1024,0), (1088,i+1)]) for i in range(len(roles))]
    held = [1088,1088,*([1024] if len(roles) == 3 else [])]
    raw["fused_models"] = [dict(kind="lane_additive_fused_v1", predicate="executed_lane_and_role_rungs_v1",
        operator=uses[0].operator, phase=D, lane=lane, reference_tuple=[1024]*len(roles), reference_ticks=10,
        covered_rungs=[qs]*len(roles), role_deltas=deltas, held_out=[trial(lane, held, 13)], evidence="trials")]
    from tests.pact_timing_fixtures import pin_dense_controls
    reference = [1024]*len(roles)
    pin_dense_controls(root, raw, raw["fused_models"][0], [(reference, 10)] + [
        (reference[:i]+[1088]+reference[i+1:], 11+i) for i in range(len(roles))])
    for j,q in enumerate(qs):
        key = f"{q}/{module}"
        rows = raw["resident_inventory"]
        rows.append(backing(key,module,"fixed.scale",3))
        rows.extend(backing(key,module,f"tessera_native.roles.{i}.words",10+i+j*4) for i in range(len(roles)))
    losses = {m: {BF+"_R1024": 20*i+1, BF+"_R1088": 0} for i,m in enumerate(roles)}
    blobs = {(m,BF+f"_R{q}"): 20+j*5 for m in roles for j,q in enumerate(qs)}
    return raw, uses, losses, blobs


def dense_catalog(uses, blobs, wire_roles=None):
    use, = uses
    roles = use.members if wire_roles is None else wire_roles
    header = len(pack_fused([(r, 1, b"x") for r in roles])) - len(roles)
    return {(use.module, BF + f"_R{q}"): header + sum(blobs[m, BF + f"_R{q}"] for m in use.members) for q in (1024, 1088)}


def dense_times(uses):
    module = uses[0].module
    high = 10 + sum(range(1, len(uses[0].members) + 1))
    return {(D, f"1024/{module}"): 10, (D, f"1088/{module}"): high}
