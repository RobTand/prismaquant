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
    from tessera.export_serving import routed_stack_resident_bytes
    from tessera.metadata import TESSERA_BF16, TESSERA_FP8, TESSERA_NVFP4

    experts = len(profiles)
    contract = {BF: None, FP8: FP8_T2, FP4: NVFP4_T2}[family]
    projections = ("gate_proj", "up_proj", "down_proj")
    hidden, intermediate = (2048, 512) if experts == 256 else (256, 256)
    native_family = {FP8:TESSERA_FP8, FP4:TESSERA_NVFP4, BF:TESSERA_BF16}[family]
    layouts = []
    for e,(g,d) in enumerate(profiles):
        for proj in projections:
            down = proj == "down_proj"
            cols = intermediate if down else hidden
            rate = (d if down else g) // (128 if family == FP4 else 256)
            layouts.append(dict(expert=e,group="w2" if down else "w13",projection=proj,rows=hidden if down else intermediate,
                                cols=cols,rates=(rate,)*cols,window_bits=14))
    from tessera.expert_classes import build_expert_metadata
    classes = build_expert_metadata(dict(w13=[[g,g] for g,d in profiles],w2=[[d] for g,d in profiles]))
    return sum(routed_stack_resident_bytes(native_family,experts,layouts,expert_classes=classes["expert_classes"],
                                           native_library="value" if family == BF else None,activation_contract=contract))


def routed_case(root, family, experts, multiclass):
    module = "model.layers.0.mlp.experts"
    projections = ("gate_proj","up_proj","down_proj")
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
    def size(profiles):
        return routed_size(family, profiles)
    raw["resident_inventory"] = [backing(f"{q}/{module}",module,"stack",size([(q,q)]*experts)) for q in qs]
    receipt, ref = seal(root, raw)
    op = receipt.scope.operators[uses[0].operator]
    losses = {r: {op.candidate(q): (i%7+1 if q == 768 else 0) for q in qs} for i,r in enumerate(roles)}
    blobs = {(r,op.candidate(q)): q//256 for r in roles for q in qs}
    return receipt, ref, uses, losses, blobs, size
