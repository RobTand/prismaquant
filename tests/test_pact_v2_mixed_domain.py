"""One CPU worker. The largest fixture owns 768 projections and folds two expert strata."""
from dataclasses import replace
from fractions import Fraction

import pytest
from tessera.fused_frame import pack_fused
from tessera.metadata import FP8_T2, NVFP4_T2
from tessera.regdirect_launch import REGDIRECT_T2_PAIR
from tessera.serving.dispatch_spec import ROUTED_WINDOW_NVFP4_T2, routed_class_launch_pair

from prismaquant.commingling_receipt import ComminglingReceipt, ComminglingScope
from prismaquant.digests import DIRECT_ASCII_STRICT, bytes_sha256hex
from prismaquant.pact_v2_binder import WorkloadCaps, decode_workload, replay_pareto_v2, solve_and_publish_v2
from prismaquant.pact_v2_block import OperatorUse
from prismaquant.pact_v2_mixed_domain import (
    UniformCensuses, compose_dense_mixed_options, compose_rate_bracket_options, compose_routed_moe_mixed_options,
    expert_profiles, verify_dense_mixed_resident_bytes, verify_rate_bracket_resident_bytes,
)
from prismaquant.pact_v2_schedule_builder import (
    BlockTopology, ModelTopology, assemble_commingling_receipt, build_physical_schedule, write_physical_schedule,
)
from tests.pact_v2_fixtures import BF, D, FP4, FP8, census_row, one_block, op_row, pin, receipt_fixture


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


def dense_case(root, roles=("gate", "up")):
    module = "qkv_proj" if len(roles) == 3 else "gate_up_proj"
    qs = (1024, 1088)
    raw = setup_scope(root, module, roles, qs)
    uses = (OperatorUse(f"1024/{module}", module, roles),)
    lane = raw["scope"]["operators"][uses[0].operator]["launches"][D]
    deltas = [controls(lane, [(1024,0), (1088,i+1)]) for i in range(len(roles))]
    held = [1088,1088,*([1024] if len(roles) == 3 else [])]
    raw["fused_models"] = [dict(kind="lane_additive_fused_v1", predicate="executed_lane_and_role_rungs_v1",
        operator=uses[0].operator, phase=D, lane=lane, reference_tuple=[1024]*len(roles), reference_ticks=10,
        covered_rungs=[qs]*len(roles), role_deltas=deltas, held_out=[trial(lane, held, 13)], evidence="trials")]
    for j,q in enumerate(qs):
        key = f"{q}/{module}"
        rows = raw["resident_inventory"]
        rows.append(backing(key,module,"fixed.scale",3))
        rows.extend(backing(key,module,f"tessera_native.roles.{i}.words",10+i+j*4) for i in range(len(roles)))
    losses = {m: {BF+"_R1024": 20*i+1, BF+"_R1088": 0} for i,m in enumerate(roles)}
    blobs = {(m,BF+f"_R{q}"): 20+j*5 for m in roles for j,q in enumerate(qs)}
    return raw, uses, losses, blobs


@pytest.mark.parametrize("roles", [("gate","up"), ("q","k","v")])
def test_dense_frame_and_storage(tmp_path, roles):
    raw, uses, losses, blobs = dense_case(tmp_path, roles)
    receipt, _ = seal(tmp_path, raw)
    options, extensions = compose_dense_mixed_options(receipt, uses, losses, blobs, role_names=roles)
    assignment = {r: BF + ("_R1088" if i == 1 else "_R1024") for i,r in enumerate(roles)}
    option, = [o for o in options if o.assignment == assignment]
    assert option.resident_bytes == (3 + sum(10+i for i in range(len(roles))) + 4,)
    assert option.phase_ms == {D: "12"}
    assert option.wire_bytes == len(pack_fused([(r, 256, bytes(blobs[r,assignment[r]])) for r in roles]))
    assert extensions > len(options)
    with pytest.raises(ValueError, match="search_limit"):
        compose_dense_mixed_options(receipt, uses, losses, blobs, role_names=roles, max_extensions=1)


def test_dense_census_refuses_missing_role_and_changed_private_backing(tmp_path):
    raw, uses, losses, blobs = dense_case(tmp_path)
    module = uses[0].module
    row = next(r for r in raw["resident_inventory"] if r["backing"] == f"1088/{module}/fixed.scale")
    row["byte_count"] += 1
    receipt, _ = seal(tmp_path, raw)
    with pytest.raises(ValueError, match="invariant backing"):
        compose_dense_mixed_options(receipt, uses, losses, blobs, role_names=("gate","up"))
    with pytest.raises(ValueError, match="missing uniform census"):
        verify_dense_mixed_resident_bytes(UniformCensuses(receipt, uses[0]), (1024, 1152))


def test_bracket_prices_high_bf16_and_checks_both_anchors(tmp_path):
    qs = (2048, 2560, 3072, 3584)
    raw = setup_scope(tmp_path, "lm_head", ("logits",), (qs[0],qs[-1]))
    uses = (OperatorUse("2048/lm_head", "lm_head", ("logits",)),)
    lane = raw["scope"]["operators"][uses[0].operator]["launches"][D]
    row = dict(kind="rate_bracket_v1", predicate="executed_lane_and_rate_bracket_v1", operator=uses[0].operator,
        phase=D, lane=lane, covered_rungs=qs, anchor_lo_q256=qs[0], anchor_hi_q256=qs[-1], anchor_lo_ticks=100,
        anchor_hi_ticks=111, held_out=[trial(lane, [2560], 104)], evidence="trials")
    raw["fused_models"] = [row]
    # BF16 native dense retains padded words, an L14 table, two scale arrays, run descriptors and column maps.
    def expected(q):
        return 512*256*(q//256)//8 + 32768 + 2*256*4 + 16 + 256*8
    raw["resident_inventory"] = [backing(f"{q}/lm_head","lm_head","native",expected(q)) for q in (qs[0],qs[-1])]
    receipt, ref = seal(tmp_path, raw)
    model, = receipt.fused_models
    options,_ = compose_rate_bracket_options(receipt, uses, {"logits": {BF+f"_R{q}": 1 for q in qs}},
                                             {("lm_head",BF+f"_R{q}"): 456+q for q in qs[1:-1]})
    assert [(o.phase_ms[D],o.resident_bytes,o.wire_bytes) for o in options] == [
        ("104",(expected(2560),),3016), ("107",(expected(3072),),3528)]
    case = one_block(tmp_path,ref.read_json(),options[0])
    caps = WorkloadCaps(None,None,None,None)
    point, = case.run(caps=caps)["points"]
    assert point["resident_by_rank"] == [expected(2560)] and point["phase_ticks"] == [104]
    tampered = replace(options[0],phase_ms={D: 105})
    assert case.run(schedule=replace(case.schedule,blocks=((tampered,),)),caps=caps)["status"] == "coverage_error"
    for q in (2047, 2049, 3585):
        with pytest.raises(ValueError, match="outside covered"):
            model.ticks_for(q, lane=model.lane)
    with pytest.raises(ValueError, match="lane crossing"):
        model.ticks_for(2560, lane=("other","decoder"))
    for b in raw["resident_inventory"]:
        b["byte_count"] += 1
        bad,_ = seal(tmp_path, raw)
        with pytest.raises(ValueError, match="formula differs"):
            verify_rate_bracket_resident_bytes(UniformCensuses(bad, uses[0]), [2560], model)
        b["byte_count"] -= 1
    row["held_out"][0]["observed_interval_ticks"] = [105,105]
    with pytest.raises(ValueError, match="exceeds"):
        seal(tmp_path, raw)


def routed_case(root, family, experts, multiclass):
    from tessera.export_serving import routed_stack_resident_bytes
    from tessera.metadata import TESSERA_BF16, TESSERA_FP8, TESSERA_NVFP4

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
    hidden, intermediate = (2048, 512) if experts == 256 else (256, 256)
    native_family = {FP8:TESSERA_FP8, FP4:TESSERA_NVFP4, BF:TESSERA_BF16}[family]
    def size(profiles):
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
    raw["resident_inventory"] = [backing(f"{q}/{module}",module,"stack",size([(q,q)]*experts)) for q in qs]
    receipt, ref = seal(root, raw)
    op = receipt.scope.operators[uses[0].operator]
    losses = {r: {op.candidate(q): (i%7+1 if q == 768 else 0) for q in qs} for i,r in enumerate(roles)}
    blobs = {(r,op.candidate(q)): q//256 for r in roles for q in qs}
    return receipt, ref, uses, losses, blobs, size


@pytest.mark.parametrize("family", [FP8, BF, FP4])
@pytest.mark.parametrize("method", ["per_projection","per_expert","expert_strata"])
def test_routed_class_prices(tmp_path, family, method):
    multi = method != "per_projection" and family != FP4
    receipt, _, uses, losses, blobs, size = routed_case(tmp_path, family, 2, multi)
    options, _ = compose_routed_moe_mixed_options(receipt, uses, losses, blobs, granularity=method, max_strata=2)
    assert options
    op = receipt.scope.operators[uses[0].operator]
    for option in options:
        rates = tuple(int(option.assignment[m].split("_R")[1].split("@")[0]) for m in uses[0].members)
        profiles = [(rates[i],rates[i+2]) for i in (0,3)]
        assert rates[0] == rates[1] and rates[3] == rates[4]
        assert option.resident_bytes == (size(profiles),)
        assert len(set(profiles)) == (2 if multi else 1)
    with pytest.raises(ValueError, match="gate"):
        expert_profiles(op, (768,1024,768)*2)
    if family == FP4:
        assert any(o.assignment[uses[0].members[0]] == op.candidate(768) and
                   o.assignment[uses[0].members[2]] == op.candidate(1024) for o in options)
        with pytest.raises(ValueError, match="experts disagree"):
            expert_profiles(op,(768,768,768,1024,1024,768))
    if family == BF:
        model, = receipt.fused_models
        shifted = replace(model, lane=routed_class_launch_pair("value", uniform=multi))
        with pytest.raises(ValueError, match="launch pair"):
            shifted.ticks_for(profiles,lane=shifted.lane)


@pytest.mark.parametrize("family", [FP8, BF])
def test_256_expert_strata_bounded_solve_and_replay(tmp_path, family):
    # Qwen4-35B-A3B text_config owns 256 experts, 2048 hidden channels and 512 intermediate channels.
    receipt, ref, uses, losses, blobs, _ = routed_case(tmp_path, family, 256, True)
    options, work = compose_routed_moe_mixed_options(receipt,uses,losses,blobs,granularity="expert_strata",
                                                     max_strata=2,max_extensions=20)
    assert 0 < len(options) <= 12 and work == 20
    module = uses[0].module
    op = receipt.scope.operators[uses[0].operator]
    menu = tuple((str(q),op.candidate(q)) for q in (768,1024))
    topo = ModelTopology((BlockTopology(0,module,module,uses[0].members,"input",module),),())
    uniform_wire = {(module,fmt):sum(len(pack_fused([(m.split(".")[-1],256,bytes(blobs[m,fmt]))]))
                                    for m in uses[0].members) for _,fmt in menu}
    built = build_physical_schedule(topo,receipt,losses,uniform_wire,{(D,k):100 for k in receipt.scope.operators},
                                    candidate_formats=menu,byte_scope="frames",extra_block_options={0:options},
                                    tuple_extensions=work)
    import json
    inputs = dict(receipt=ref,expected_scope=json.loads(ref.path.read_bytes())["scope"],
                  schedule=write_physical_schedule(built,tmp_path/"schedule"),workload=decode_workload(),
                  caps=WorkloadCaps(None,None,None,None),objective="decode_ms",goal="frontier")
    doc = solve_and_publish_v2(**inputs)
    assert doc["status"] == "complete"
    assert any(len(set(p["assignment"].values())) > 1 for p in doc["points"])
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    assert len(replay_pareto_v2(doc,raw,bytes_sha256hex(raw),point_id=None,**inputs)) == len(doc["points"])


def test_measured_dense_tuple_uses_exact_census_and_whole_invocation(tmp_path):
    raw, uses, losses, blobs = dense_case(tmp_path)
    use, = uses
    key = f"measured/{use.module}"
    raw["scope"]["operators"][key] = dict(raw["scope"]["operators"][use.operator],reference_rungs=(1088,1024))
    for name,size in (("fixed.scale",3),("tessera_native.roles.0.words",14),("tessera_native.roles.1.words",11)):
        raw["resident_inventory"].append(backing(key,use.module,name,size))
    receipt,_ = seal(tmp_path, raw)
    options,work = compose_dense_mixed_options(receipt,uses,losses,blobs,role_names=use.members,
                                               measured_ticks={(1088,1024): {D:7}})
    option, = options
    assert option.time_source == "measured_whole_tuple" and option.phase_ms == {D:"7"}
    assert option.operators[0].operator == key and option.resident_bytes == (28,) and work == 1


def test_bracket_and_additive_models_share_operator_but_reject_duplicate_kind(tmp_path):
    raw, uses, _, _ = dense_case(tmp_path)
    use, = uses
    lane = raw["scope"]["operators"][use.operator]["launches"][D]
    bracket = dict(kind="rate_bracket_v1", predicate="executed_lane_and_rate_bracket_v1", phase=D, operator=use.operator,
        lane=lane, covered_rungs=[1024,1088], anchor_lo_q256=1024, anchor_hi_q256=1088, anchor_lo_ticks=10,
        anchor_hi_ticks=13, held_out=[], evidence="trials")
    raw["fused_models"].append(bracket)
    receipt,_ = seal(tmp_path, raw)
    assert {m.kind for m in receipt.fused_models} == {"lane_additive_fused_v1","rate_bracket_v1"}
    assert assemble_commingling_receipt(**dict(raw,fused_models=receipt.fused_models)).receipt["fused_models"] == (
        assemble_commingling_receipt(**raw).receipt["fused_models"])
    raw["fused_models"].append(bracket)
    with pytest.raises(ValueError, match="duplicate fused model"):
        seal(tmp_path, raw)


def test_weighted_window_prices_match_exhaustive_profiles_and_bound_launch(tmp_path):
    from itertools import product
    receipt, ref, uses, losses, blobs, size = routed_case(tmp_path,BF,2,True)
    options, _ = compose_routed_moe_mixed_options(receipt,uses,losses,blobs,granularity="per_expert")
    members = uses[0].members
    candidates = []
    for pairs in product(product((768,1024), repeat=2), repeat=2):
        if pairs[0] == pairs[1]:
            continue
        rates = [q for g,d in pairs for q in (g,g,d)]
        formats = tuple(BF+f"_R{q}" for q in rates)
        ticks = 105 + round(Fraction(sum((e+1)*(3*(g==1024) - 2*(d==1024)) for e,(g,d) in enumerate(pairs)),3))
        wire = sum(len(pack_fused([(m.split(".")[-1],256,bytes(blobs[m,f]))])) for m,f in zip(members,formats))
        score = (sum(losses[m][f] for m,f in zip(members,formats)), wire, size(pairs), ticks)
        candidates.append((score, tuple(sorted(zip(members,formats)))))
    frontier = {}
    for score, assignment in sorted(candidates):
        if not any(all(a <= b for a,b in zip(earlier,score)) for earlier in frontier.values()):
            frontier[assignment] = score
    assert {tuple(sorted(o.assignment.items())): (int(o.loss),o.wire_bytes,o.resident_bytes[0],int(o.phase_ms[D]))
            for o in options} == frontier
    case = one_block(tmp_path,ref.read_json(),options[0])
    caps = WorkloadCaps(None,None,None,None)
    point, = case.run(caps=caps)["points"]
    assert point["breakdown"]["blocks"][0]["entry"] == [list(routed_class_launch_pair("value"))]
    for bad in (replace(options[0],resident_bytes=(options[0].resident_bytes[0]+1,)),
                replace(options[0],phase_ms={D: int(options[0].phase_ms[D])+1})):
        refused = case.run(schedule=replace(case.schedule,blocks=((bad,),)),caps=caps)
        assert refused["status"] == "coverage_error"


def test_mixed_full_census_binds_exact_bytes_and_ticks(tmp_path):

    raw, uses, losses, blobs = dense_case(tmp_path)
    receipt, ref = seal(tmp_path, raw)
    options, _ = compose_dense_mixed_options(receipt, uses, losses, blobs, role_names=uses[0].members)
    option = next(o for o in options if o.assignment["up"] == BF+"_R1088")
    wire = ref.read_json()
    case = one_block(tmp_path, wire, option)
    point, = case.run(caps=WorkloadCaps(None,None,None,None))["points"]
    assert point["resident_by_rank"] == [28] and point["phase_ticks"] == [12]
    for bad in (replace(option,resident_bytes=(29,)), replace(option,phase_ms={D: 13}),
                replace(option,time_source="isolated"), replace(option,time_source="measured_whole_tuple")):
        refusal = case.run(schedule=replace(case.schedule,blocks=((bad,),)))
        assert refusal["status"] == "coverage_error" and not refusal["points"]


def test_build_mixed_menu_preserves_uniform_bytes_and_replays(tmp_path):

    raw, uses, losses, blobs = dense_case(tmp_path)
    receipt, ref = seal(tmp_path, raw)
    member_order = uses[0].members
    module = uses[0].module
    topology = ModelTopology((BlockTopology(0,module,module,member_order,"input",module),),())
    candidates = tuple((str(q),BF+f"_R{q}") for q in (1024,1088))
    from tessera.fused_frame import pack_fused
    frames = {(module,fmt):len(pack_fused([(m,256,bytes(blobs[m,fmt])) for m in member_order]))
              for _,fmt in candidates}
    args = (topology,receipt,losses,frames,{(D,f"1024/{module}"):10,(D,f"1088/{module}"):13})
    kwargs = dict(candidate_formats=candidates,byte_scope="whole frames")
    uniform = build_physical_schedule(*args,**kwargs)
    assert uniform.raw_bytes == build_physical_schedule(*args,extra_block_options={},tuple_extensions=0,**kwargs).raw_bytes
    options, work = compose_dense_mixed_options(receipt,uses,losses,blobs,role_names=member_order)
    built = build_physical_schedule(*args,extra_block_options={0:options},tuple_extensions=work,**kwargs)
    assert built.uniform_reference_stats == uniform.uniform_reference_stats and built.schedule["tuple_extensions"] == work
    for bad in ((options[0],options[0]), (replace(options[0],resident_bytes=(1,)),),
                (replace(options[0],operators=(replace(uses[0],members=member_order[::-1]),)),)):
        with pytest.raises(ValueError):
            build_physical_schedule(*args,extra_block_options={0:bad},**kwargs)
    inputs = dict(receipt=ref,expected_scope=raw["scope"],schedule=write_physical_schedule(built,tmp_path/"mixed"),
                  workload=decode_workload(),caps=WorkloadCaps(None,None,None,12),objective="decode_ms",goal="frontier")
    result = solve_and_publish_v2(**inputs)
    assert result["status"] == "complete"
    selected = min(result["points"],key=lambda p:p["loss"])
    assert selected["assignment"] == {"gate":BF+"_R1024","up":BF+"_R1088"} and selected["loss"] == 1
    data = DIRECT_ASCII_STRICT.encoded(result)
    assert len(replay_pareto_v2(result,data,bytes_sha256hex(data),point_id=None,**inputs)) == len(result["points"])


def test_mixed_backing_identity_and_scope_pin(tmp_path):
    raw, uses, losses, blobs = dense_case(tmp_path)
    module = uses[0].module
    owners = [(f"{q}/{module}",module,"shared.table") for q in (1024,1088)]
    row = dict(census_row(0,"shared",7,owners),evidence="resident_tensors")
    raw["resident_inventory"].append(row)
    receipt,_ = seal(tmp_path, raw)
    census = UniformCensuses(receipt,uses[0])
    assert verify_dense_mixed_resident_bytes(census, (1024,1088)) == 35
    row["owners"].pop()
    receipt,_ = seal(tmp_path, raw)
    with pytest.raises(ValueError,match="invariant backing"):
        compose_dense_mixed_options(receipt,uses,losses,blobs,role_names=uses[0].members)
    with pytest.raises(ValueError,match="runtime pin"):
        UniformCensuses(replace(receipt,scope=replace(receipt.scope,tessera_commit="0"*40)),uses[0])
