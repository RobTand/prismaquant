"""One CPU worker. The largest fixture owns 768 projections and folds two expert strata."""
from dataclasses import asdict, replace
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
    DenseMixedSpec, RateBracketSpec, RoutedMixedSpec, UniformCensuses, compose_dense_mixed_options, compose_rate_bracket_options, compose_routed_moe_mixed_options,
    expert_profiles, verify_dense_mixed_resident_bytes, verify_rate_bracket_resident_bytes,
)
from prismaquant.pact_v2_schedule_builder import (
    BlockTopology, ModelTopology, assemble_commingling_receipt, build_physical_schedule, write_physical_schedule,
)
from tests.pact_v2_fixtures import BF, D, FP4, FP8, census_row, one_block, op_row, pin, receipt_fixture
from tests.tessera_producer_process import run_producer_script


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


def nested(table):
    return {a: {k: v for (j, k), v in table.items() if j == a} for a, _ in table}


def price_in_fresh_process(root, ref, cfg, expected):
    out = root / "fresh-schedule"
    run_producer_script(root, "from prismaquant.pact_v2_schedule_builder import main\nmain()",
                        "--inputs", str(cfg.path), "--inputs-sha256", cfg.sha256,
                        "--receipt", str(ref.path), "--receipt-sha256", ref.sha256, "--output", str(out))
    assert out.read_bytes() == expected


def backing(key, module, name, size):
    return dict(census_row(0, f"{key}/{name}", size, [(key,module,name)]), evidence="resident_tensors")


def dense_case(root, roles=("gate", "up"), module=None):
    module = module or ("qkv_proj" if len(roles) == 3 else "gate_up_proj")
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


def dense_catalog(uses, blobs, wire_roles=None):
    use, = uses
    roles = use.members if wire_roles is None else wire_roles
    header = len(pack_fused([(r, 1, b"x") for r in roles])) - len(roles)
    return {(use.module, BF + f"_R{q}"): header + sum(blobs[m, BF + f"_R{q}"] for m in use.members) for q in (1024, 1088)}


def dense_times(uses):
    module = uses[0].module
    high = 10 + sum(range(1, len(uses[0].members) + 1))
    return {(D, f"1024/{module}"): 10, (D, f"1088/{module}"): high}


def routed_catalog_and_times(receipt, uses, blobs):
    use, = uses
    op = receipt.scope.operators[use.operator]
    fmts = [op.candidate(q) for q in (768, 1024)]
    frames = {(use.module, fmt): sum(len(pack_fused([(m.rsplit(".", 1)[-1], 256, bytes(blobs[m, fmt]))]))
                                     for m in use.members) for fmt in fmts}
    times = {(D, use.operator): 100, (D, f"1024/{use.module}"): 101}
    return frames, times


@pytest.mark.parametrize("roles", [("gate","up"), ("q","k","v")])
def test_dense_frame_and_storage(tmp_path, roles):
    raw, uses, losses, blobs = dense_case(tmp_path, roles)
    receipt, _ = seal(tmp_path, raw)
    frames, times = dense_catalog(uses, blobs), dense_times(uses)
    result = compose_dense_mixed_options(receipt, uses, losses, blobs, role_names=roles,
                                         wire_bytes=frames, isolated_phase_ms=times)
    options = result.options
    assignment = {r: BF + ("_R1088" if i == 1 else "_R1024") for i,r in enumerate(roles)}
    option, = [o for o in options if o.assignment == assignment]
    assert option.resident_bytes == (3 + sum(10+i for i in range(len(roles))) + 4,)
    assert option.phase_ms == {D: "12"}
    assert option.wire_bytes == len(pack_fused([(r, 256, bytes(blobs[r,assignment[r]])) for r in roles]))
    assert result.tuple_extensions > len(options)
    with pytest.raises(ValueError, match="search_limit"):
        compose_dense_mixed_options(receipt, uses, losses, blobs, role_names=roles,
                                    wire_bytes=frames, isolated_phase_ms=times, max_extensions=1)
    with pytest.raises(TypeError):
        compose_dense_mixed_options(receipt, uses, losses, blobs, role_names=roles)
    with pytest.raises(ValueError, match="wire catalog"):
        compose_dense_mixed_options(receipt, uses, losses, dict.fromkeys(blobs, 1), role_names=roles,
                                    wire_bytes=frames, isolated_phase_ms=times)
    with pytest.raises(ValueError, match="reference timing"):
        compose_dense_mixed_options(receipt, uses, losses, blobs, role_names=roles,
                                    wire_bytes=frames, isolated_phase_ms=times | {(D, uses[0].operator): 99})


def test_dense_census_refuses_missing_role_and_changed_private_backing(tmp_path):
    raw, uses, losses, blobs = dense_case(tmp_path)
    module = uses[0].module
    row = next(r for r in raw["resident_inventory"] if r["backing"] == f"1088/{module}/fixed.scale")
    row["byte_count"] += 1
    receipt, _ = seal(tmp_path, raw)
    with pytest.raises(ValueError, match="invariant backing"):
        compose_dense_mixed_options(receipt, uses, losses, blobs, role_names=("gate","up"),
                                    wire_bytes=dense_catalog(uses, blobs), isolated_phase_ms=dense_times(uses))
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
    times = {(D, "2048/lm_head"): 100, (D, "3584/lm_head"): 111}
    menu = compose_rate_bracket_options(receipt, uses, {"logits": {BF+f"_R{q}": 1 for q in qs}},
                                             {("lm_head",BF+f"_R{q}"): 456+q for q in qs[1:-1]}, times)
    options = menu.options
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
    losses = {"logits": {BF+f"_R{q}": 1 for q in qs}}
    frames = {("lm_head", BF+f"_R{q}"): q+456 for q in qs}
    kwargs = dict(candidate_formats=[(str(q), BF+f"_R{q}") for q in (2048,3584)],
                  mixed_specs={0: RateBracketSpec()}, byte_scope="frames")
    topo = single_topology(uses[0])
    built = build_physical_schedule(topo, receipt, losses, frames, times, **kwargs)
    assert built.schedule["tuple_extensions"] == 2
    cfg = pin(tmp_path, "bracket-input", dict(expected_scope=raw["scope"], topology=asdict(topo), b2_losses=losses,
        wire_bytes=nested(frames), isolated_phase_ms=nested(times), candidate_formats=kwargs["candidate_formats"],
        byte_scope="frames", mixed_specs={"0": {"kind": "rate_bracket"}}))
    price_in_fresh_process(tmp_path, ref, cfg, built.raw_bytes)
    for cell in times:
        for bad in (times | {cell: times[cell]+1}, {k:v for k,v in times.items() if k != cell}):
            with pytest.raises(ValueError, match="anchor timing"):
                compose_rate_bracket_options(receipt, uses, losses, frames, bad)
            with pytest.raises(ValueError, match="timing"):
                build_physical_schedule(topo, receipt, losses, frames, bad, **kwargs)
    for bad in (frames | {("lm_head",BF+"_R3072"): 0}, {k:v for k,v in frames.items() if k[1] != BF+"_R3072"}):
        with pytest.raises(ValueError, match="wire bytes"):
            build_physical_schedule(topo, receipt, losses, bad, times, **kwargs)
    raw["scope"]["operators"]["3072/lm_head"] = dict(raw["scope"]["operators"][uses[0].operator], reference_rungs=[3072])
    raw["resident_inventory"].append(backing("3072/lm_head","lm_head","native",expected(3072)+1))
    exact,_ = seal(tmp_path,raw)
    with pytest.raises(ValueError, match="exact census"):
        compose_rate_bracket_options(exact, uses, losses, frames, times)
    row["held_out"][0]["q"] = [2560]*7
    with pytest.raises(ValueError, match="tuple width"):
        seal(tmp_path, raw)
    row["held_out"][0]["q"] = [2560]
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
    frames, times = routed_catalog_and_times(receipt, uses, blobs)
    options = compose_routed_moe_mixed_options(receipt, uses, losses, blobs, granularity=method, max_strata=2,
                                               wire_bytes=frames, isolated_phase_ms=times).options
    assert options
    with pytest.raises(TypeError):
        compose_routed_moe_mixed_options(receipt, uses, losses, blobs, granularity=method, max_strata=2)
    with pytest.raises(ValueError, match="wire catalog"):
        compose_routed_moe_mixed_options(receipt, uses, losses, dict.fromkeys(blobs, 1), granularity=method, max_strata=2,
                                         wire_bytes=frames, isolated_phase_ms=times)
    with pytest.raises(ValueError, match="reference timing"):
        compose_routed_moe_mixed_options(receipt, uses, losses, blobs, granularity=method, max_strata=2,
                                         wire_bytes=frames, isolated_phase_ms=times | {(D, uses[0].operator): 200})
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
    module = uses[0].module
    op = receipt.scope.operators[uses[0].operator]
    menu = tuple((str(q),op.candidate(q)) for q in (768,1024))
    topo = ModelTopology((BlockTopology(0,module,module,uses[0].members,"input",module),),())
    uniform_wire = {(module,fmt):sum(len(pack_fused([(m.split(".")[-1],256,bytes(blobs[m,fmt]))]))
                                    for m in uses[0].members) for _,fmt in menu}
    times = {(D,k):100 for k in receipt.scope.operators}
    mixed = compose_routed_moe_mixed_options(receipt,uses,losses,blobs,granularity="expert_strata",
                                             wire_bytes=uniform_wire,isolated_phase_ms=times,
                                             max_strata=2,max_extensions=20)
    assert 0 < len(mixed.options) <= 12 and mixed.tuple_extensions == 20
    built = build_physical_schedule(topo,receipt,losses,uniform_wire,times,
                                    candidate_formats=menu,byte_scope="frames",mixed_specs={0:RoutedMixedSpec("expert_strata", max_strata=2, max_extensions=20)},
                                    role_blob_bytes=blobs)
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
    frames = {(use.module,BF+f"_R{q}"): n for q,n in [(1024,84),(1088,94)]}
    times = {(D,use.operator): 10, (D,"1088/"+use.module): 13}
    menu = compose_dense_mixed_options(receipt,uses,losses,blobs,role_names=use.members,
                                       wire_bytes=frames,isolated_phase_ms=times | {(D,key):7},
                                       measured_ticks={(1088,1024): {D:7}})
    option, = menu.options
    assert option.time_source == "measured_whole_tuple" and option.phase_ms == {D:"7"}
    assert option.operators[0].operator == key and option.resident_bytes == (28,) and menu.tuple_extensions == 1

    topo = single_topology(use)
    args = (topo, receipt, losses, frames)
    kwargs = dict(candidate_formats=[(str(q),BF+f"_R{q}") for q in (1024,1088)], byte_scope="frames",
                  role_blob_bytes=blobs, mixed_specs={0:DenseMixedSpec(use.members, measured_tuples=((1088,1024),))})
    assert build_physical_schedule(*args, times | {(D,key):7}, **kwargs).schedule["blocks"][0][-1]["phase_ms"] == {D:"7"}
    assert build_physical_schedule(*args, times | {(D,key):8}, **kwargs).schedule["blocks"][0][-1]["phase_ms"] == {D:"8"}
    with pytest.raises(ValueError, match="whole-tuple timing"):
        build_physical_schedule(*args, times, **kwargs)
    raw["resident_inventory"][-1]["byte_count"] += 1
    bad, _ = seal(tmp_path, raw)
    with pytest.raises(ValueError, match="exact census"):
        verify_dense_mixed_resident_bytes(UniformCensuses(bad, use), (1088,1024))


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
    frames, times = routed_catalog_and_times(receipt, uses, blobs)
    options = compose_routed_moe_mixed_options(receipt,uses,losses,blobs,granularity="per_expert",
                                               wire_bytes=frames,isolated_phase_ms=times).options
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
    options = compose_dense_mixed_options(receipt, uses, losses, blobs, role_names=uses[0].members,
                                          wire_bytes=dense_catalog(uses, blobs), isolated_phase_ms=dense_times(uses)).options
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
    assert uniform.raw_bytes == build_physical_schedule(*args,mixed_specs={},**kwargs).raw_bytes
    menu = compose_dense_mixed_options(receipt,uses,losses,blobs,role_names=member_order,
                                       wire_bytes=frames,isolated_phase_ms=args[4])
    options = menu.options
    built = build_physical_schedule(*args,mixed_specs={0:DenseMixedSpec(member_order)},role_blob_bytes=blobs,**kwargs)
    assert built.uniform_reference_stats == uniform.uniform_reference_stats and built.schedule["tuple_extensions"] == menu.tuple_extensions
    for bad in ((options[0],options[0]), (replace(options[0], wire_bytes=1),), (replace(options[0],resident_bytes=(1,)),),
                (replace(options[0],operators=(replace(uses[0],members=member_order[::-1]),)),)):
        with pytest.raises(TypeError, match="extra_block_options"):
            build_physical_schedule(*args,extra_block_options={0:replace(menu, options=bad)},role_blob_bytes=blobs,**kwargs)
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
        compose_dense_mixed_options(receipt,uses,losses,blobs,role_names=uses[0].members,
                                    wire_bytes=dense_catalog(uses, blobs),isolated_phase_ms=dense_times(uses))
    with pytest.raises(ValueError,match="runtime pin"):
        UniformCensuses(replace(receipt,scope=replace(receipt.scope,tessera_commit="0"*40)),uses[0])


def single_topology(use):
    return ModelTopology((BlockTopology(0, use.module, use.module, use.members, "input", use.module),), ())


def test_mixed_tuple_survives_dominating_uniform_outside_menu(tmp_path):
    from prismaquant.pact_exact_v2 import Limits
    raw, uses, losses, blobs = dense_case(tmp_path)
    use, = uses
    for prices in losses.values():
        prices.update({BF+"_R1024": 0, BF+"_R1088": 1})
    receipt, ref = seal(tmp_path,raw)
    frames = {(use.module,BF+"_R1024"):84, (use.module,BF+"_R1088"):94}
    times = {(D,use.operator):10, (D,"1088/"+use.module):13}
    menu = compose_dense_mixed_options(receipt, uses, losses, blobs, role_names=use.members,
                                       wire_bytes=frames, isolated_phase_ms=times)
    option, = menu.options
    assert (option.assignment, option.wire_bytes) == ({"gate":BF+"_R1088","up":BF+"_R1024"},89)
    # Both uniform tuples have controls. Only R1088 is available as a measured schedule choice.
    args = (single_topology(use), receipt, losses, frames, times)
    kwargs = dict(byte_scope="frames", candidate_formats=[("1088",BF+"_R1088")], mixed_specs={0:[DenseMixedSpec(use.members)]})
    with pytest.raises(ValueError, match="missing role blob bytes"):
        build_physical_schedule(*args, **kwargs)
    with pytest.raises(ValueError, match="tuple_extensions"):
        replace(menu, tuple_extensions=0)
    with pytest.raises(ValueError, match="declarative mixed spec"):
        build_physical_schedule(*args, role_blob_bytes=blobs, **(kwargs | {"mixed_specs": {0: replace(menu, tuple_extensions=1)}}))
    built = build_physical_schedule(*args, role_blob_bytes=blobs, **kwargs)
    assert built.schedule["tuple_extensions"] == 6
    with pytest.raises(ValueError, match="wire catalog"):
        build_physical_schedule(*args, role_blob_bytes=blobs, **(kwargs | {"mixed_specs": {0: DenseMixedSpec(("g", "u"))}}))
    inputs = dict(receipt=ref, expected_scope=raw["scope"], schedule=write_physical_schedule(built,tmp_path/"physical"),
                  workload=decode_workload(), caps=WorkloadCaps(89,None,None,None), objective="decode_ms")
    point, = solve_and_publish_v2(**inputs)["points"]
    assert point["assignment"] == option.assignment and point["wire_bytes"] == 89
    assert solve_and_publish_v2(**inputs, limits=Limits(max_transitions=menu.tuple_extensions-1))["status"] == "search_limit"
    key = "mixed/"+use.module
    raw["scope"]["operators"][key] = dict(raw["scope"]["operators"][use.operator], reference_rungs=[1088,1024])
    for name, size in (("fixed.scale",3),("tessera_native.roles.0.words",14),("tessera_native.roles.1.words",11)):
        raw["resident_inventory"].append(backing(key,use.module,name,size))
    receipt, _ = seal(tmp_path,raw)
    measured = compose_dense_mixed_options(receipt,uses,losses,blobs,role_names=use.members,
                                           wire_bytes=frames,isolated_phase_ms=times | {(D,key):11},
                                           measured_ticks={(1024,1024):{D:10},(1088,1024):{D:11}})
    assert [o.assignment for o in measured.options] == [option.assignment]


def test_qwen4_sliced_qkvz_schedule_cli_round_trip(tmp_path):
    from prismaquant.pact_v2_schedule_builder import main
    roles = ("in_proj_qkv","in_proj_z")
    raw, uses, losses, blobs = dense_case(tmp_path, roles, "model.layers.0.linear_attn.in_proj_qkvz")
    use, = uses
    groups = (("q","k","v"),("z",))
    for i,q in enumerate((1024,1088)):
        key = f"{q}/{use.module}"
        raw["scope"]["operators"][key]["role_rows"] = [8192,4096]
        raw["resident_inventory"].extend(backing(key,use.module,f"tessera_native.roles.{j}.words",n)
                                         for j,n in ((2,12+4*i),(3,13+4*i)))
    receipt, ref = seal(tmp_path,raw)
    fmts = [(str(q),BF+f"_R{q}") for q in (1024,1088)]
    frames = {(use.module,fmt): len(pack_fused([(r,1,b"x") for r in "qkvz"]))-4+sum(blobs[m,fmt] for m in roles)
              for _,fmt in fmts}
    times = {(D,f"{q}/{use.module}"): t for q,t in ((1024,10),(1088,13))}
    menu = compose_dense_mixed_options(receipt,uses,losses,blobs,member_wire_roles=groups,
                                       wire_bytes=frames,isolated_phase_ms=times)
    # Low q/k/v private backings occupy 10+11+12 bytes. High z occupies 17 bytes, plus 3 fixed bytes.
    option, = [o for o in menu.options if o.assignment[roles[1]] == BF+"_R1088"]
    assert option.resident_bytes == (53,) and option.phase_ms == {D:"12"}
    assert option.wire_bytes == len(pack_fused([("q",2048,b"q"*5),("k",2048,b"k"*5),
                                                ("v",4096,b"v"*10),("z",4096,b"z"*25)]))
    with pytest.raises(ValueError, match="wire role ownership"):
        compose_dense_mixed_options(receipt,uses,losses,blobs,role_names=roles,
                                    wire_bytes=frames,isolated_phase_ms=times)
    topo = single_topology(use)
    spec = DenseMixedSpec(tuple("qkvz"), groups)
    args = dict(candidate_formats=fmts,byte_scope="frames",role_blob_bytes=blobs)
    with pytest.raises(ValueError, match="wire role ownership"):
        build_physical_schedule(topo,receipt,losses,frames,times,mixed_specs={0:replace(spec,member_wire_roles=(("q",),("k","v","z")))},**args)
    # Reversed Qwen4 role_order must not assign Q/K/V shards 0..2 to in_proj_z.
    rev_roles = ("in_proj_z", "in_proj_qkv")
    rev_raw, rev_uses, rev_losses, rev_blobs = dense_case(tmp_path, rev_roles, "model.layers.0.linear_attn.in_proj_qkvz")
    for i, q in enumerate((1024, 1088)):
        key = f"{q}/{rev_uses[0].module}"
        rev_raw["scope"]["operators"][key]["role_rows"] = [4096, 8192]
        rev_raw["resident_inventory"].extend(backing(key, rev_uses[0].module, f"tessera_native.roles.{j}.words", n)
                                             for j, n in ((2, 12 + 4 * i), (3, 13 + 4 * i)))
    rev_receipt, _ = seal(tmp_path, rev_raw)
    rev_frames = dense_catalog(rev_uses, rev_blobs, wire_roles=tuple("qkvz"))
    with pytest.raises(ValueError, match="wire role ownership"):
        build_physical_schedule(single_topology(rev_uses[0]), rev_receipt, rev_losses, rev_frames, dense_times(rev_uses),
                                mixed_specs={0: spec}, candidate_formats=fmts, byte_scope="frames", role_blob_bytes=rev_blobs)
    # Three-member Qwen4 in_proj_qkvz must also fail closed rather than bypassing the two-owner check.
    three_roles = ("in_proj_qkv", "in_proj_z", "in_proj_a")
    three_raw, three_uses, three_losses, three_blobs = dense_case(tmp_path, three_roles, "model.layers.0.linear_attn.in_proj_qkvz")
    for i, q in enumerate((1024, 1088)):
        key = f"{q}/{three_uses[0].module}"
        three_raw["scope"]["operators"][key]["role_rows"] = [8192, 4096, 256]
        three_raw["resident_inventory"].append(backing(key, three_uses[0].module, "tessera_native.roles.3.words", 13 + 4 * i))
    three_receipt, _ = seal(tmp_path, three_raw)
    three_frames = dense_catalog(three_uses, three_blobs, wire_roles=tuple("qkvz"))
    with pytest.raises(ValueError, match="wire role ownership"):
        build_physical_schedule(single_topology(three_uses[0]), three_receipt, three_losses, three_frames, dense_times(three_uses),
                                mixed_specs={0: DenseMixedSpec(tuple("qkvz"), (("q", "k"), ("v",), ("z",)))},
                                candidate_formats=fmts, byte_scope="frames", role_blob_bytes=three_blobs)
    built = build_physical_schedule(topo,receipt,losses,frames,times,mixed_specs={0:spec},**args)
    cfg = pin(tmp_path,"inputs",dict(expected_scope=raw["scope"],topology=asdict(topo),b2_losses=losses,
        wire_bytes=nested(frames),isolated_phase_ms=nested(times),
        candidate_formats=fmts,byte_scope="frames",mixed_specs={"0":[dict(kind="dense_mixed", **asdict(spec))]},role_blob_bytes=nested(blobs)))
    out = tmp_path/"from-cli"
    main(["--inputs",str(cfg.path),"--inputs-sha256",cfg.sha256,"--receipt",str(ref.path),
          "--receipt-sha256",ref.sha256,"--output",str(out)])
    assert out.read_bytes() == built.raw_bytes
    price_in_fresh_process(tmp_path, ref, cfg, built.raw_bytes)
    request = cfg.read_json()
    for injection in ({"extra_block_options": {"0": {"options": [], "tuple_extensions": 1}}},
                      {"mixed_specs": {"0": {**request["mixed_specs"]["0"][0], "tuple_extensions": 1}}}):
        forged = pin(tmp_path, "forged", request | injection)
        rejected = tmp_path / "rejected"
        with pytest.raises(SystemExit) as error:
            main(["--inputs", str(forged.path), "--inputs-sha256", forged.sha256, "--receipt", str(ref.path),
                  "--receipt-sha256", ref.sha256, "--output", str(rejected)])
        assert error.value.code == 2 and not rejected.exists()
    result = solve_and_publish_v2(receipt=ref,expected_scope=raw["scope"],schedule=write_physical_schedule(built,out),
        workload=decode_workload(),caps=WorkloadCaps(None,None,None,12),objective="decode_ms")
    assert result["points"][0]["assignment"] == option.assignment


def test_routed_holdout_and_histogram_expert_roster(tmp_path):
    from prismaquant.commingling_receipt import RoutedClassAdditiveModel
    receipt, ref, _, _, _, _ = routed_case(tmp_path, FP8, 2, False)
    model, = ref.read_json()["fused_models"]
    lane = model["lane"]
    cancelled = model | dict(w13_deltas=controls(lane,[(768,0),(1024,50)]),w2_deltas=controls(lane,[(768,0),(1024,-49)]),
                             held_out=[trial(lane,[1024]*4,101)])
    with pytest.raises(ValueError, match="class held-out"):
        RoutedClassAdditiveModel.parse(cancelled, receipt.scope, receipt.evidence)
    wider = model | dict(covered_w2_rungs=[512,768,1024],w2_deltas=controls(lane,[(512,1),(768,0),(1024,-2)]))
    with pytest.raises(ValueError, match="class held-out"):
        RoutedClassAdditiveModel.parse(wider, receipt.scope, receipt.evidence)
    wider["held_out"] = [trial(lane,[1024,512]*2,104)]
    assert RoutedClassAdditiveModel.parse(wider, receipt.scope, receipt.evidence).ticks_for([(1024,512)]*2,lane=tuple(lane)) == 104
    model.update(class_count_bounds=[1,2],class_overhead_ticks=controls(lane, [(1,0),(2,999)]))
    with pytest.raises(ValueError, match="class held-out"):
        RoutedClassAdditiveModel.parse(model,receipt.scope,receipt.evidence)
    model["held_out"] = [trial(lane,[768,768,1024,768],1101)]
    assert RoutedClassAdditiveModel.parse(model,receipt.scope,receipt.evidence).admits_classes(2)
    for histogram in ({"0/0":1},{"0/0":1,"0/1":2,"0/2":1000}):
        with pytest.raises(ValueError, match="routing histogram"):
            RoutedClassAdditiveModel.parse(model,replace(receipt.scope,routing_histogram=histogram),receipt.evidence)
    with pytest.raises(ValueError, match="held-out stratum"):
        RoutedClassAdditiveModel.parse(model | {"held_out": [trial(lane,[768,768,1024,768],1101) | {"stratum": "undeclared"}]},
                                       receipt.scope, receipt.evidence)
    # Zero-weight experts cannot satisfy mixed held-out coverage on routed experts.
    zero_routed = model | dict(
        routing_histogram=[0, 2],
        class_count_bounds=[1, 2],
        class_overhead_ticks=controls(lane, [(1, 0), (2, 0)]),
        w13_deltas=controls(lane, [(768, 0), (1024, 50)]),
        w2_deltas=controls(lane, [(768, 0), (1024, -49)]),
        held_out=[trial(lane, [1024, 768, 768, 768], 100)],
    )
    with pytest.raises(ValueError, match="routed experts"):
        RoutedClassAdditiveModel.parse(zero_routed, replace(receipt.scope, routing_histogram={"0/0": 0, "0/1": 2}), receipt.evidence)
    # Every required stratum must independently exercise mixed routed rungs (not a uniform reference).
    two_strata = replace(receipt.scope, required_fused_strata=("corner", "tail"))
    one_ref = model | dict(
        class_count_bounds=[1, 1],
        class_overhead_ticks=controls(lane, [(1, 0)]),
        held_out=[trial(lane, [1024, 768, 1024, 768], 103), trial(lane, [768, 768, 768, 768], 100) | {"stratum": "tail"}],
    )
    with pytest.raises(ValueError, match="routed experts"):
        RoutedClassAdditiveModel.parse(one_ref, two_strata, receipt.evidence)
    # Inactive expert diversity alone cannot satisfy needs_independent on the single active expert.
    idle_independent = model | dict(
        routing_histogram=[2, 0],
        covered_w2_rungs=[512, 768, 1024],
        class_count_bounds=[1, 2],
        class_overhead_ticks=controls(lane, [(1, 0), (2, 0)]),
        w13_deltas=controls(lane, [(768, 0), (1024, 3)]),
        w2_deltas=controls(lane, [(512, -45), (768, 0), (1024, -2)]),
        held_out=[trial(lane, [1024, 768, 768, 768], 103)],
    )
    with pytest.raises(ValueError, match="class held-out"):
        RoutedClassAdditiveModel.parse(idle_independent, replace(receipt.scope, routing_histogram={"0/0": 2, "0/1": 0}), receipt.evidence)
    # Routed minimum runtime must evaluate reachable class counts rather than summing incompatible minima.
    tight = model | dict(
        routing_histogram=[1, 2],
        class_count_bounds=[1, 2],
        class_overhead_ticks=controls(lane, [(1, 0), (2, -10)]),
        w13_deltas=controls(lane, [(768, 0), (1024, -50)]),
        w2_deltas=controls(lane, [(768, 0), (1024, -40)]),
        held_out=[trial(lane, [1024, 1024, 1024, 768], 27)],
    )
    tight_scope = replace(receipt.scope, routing_histogram={"0/0": 1, "0/1": 2})
    parsed_tight = RoutedClassAdditiveModel.parse(tight, tight_scope, receipt.evidence)
    assert parsed_tight.ticks_for([(1024, 1024), (1024, 1024)], lane=tuple(lane)) == 10
    assert parsed_tight.ticks_for([(1024, 768), (1024, 1024)], lane=tuple(lane)) == 13
    with pytest.raises(ValueError, match="decode timing must be positive"):
        RoutedClassAdditiveModel.parse(
            tight | dict(reference_ticks=90, held_out=[trial(lane, [1024, 1024, 1024, 768], 17)]),
            tight_scope, receipt.evidence,
        )


def test_same_window_operator_binds_uniform_and_class_lane(tmp_path):
    _, single_ref, _, _, _, _ = routed_case(tmp_path, BF, 2, False)
    _, multi_ref, uses, losses, blobs, _ = routed_case(tmp_path, BF, 2, True)
    wire = multi_ref.read_json()
    wire["fused_models"].extend(single_ref.read_json()["fused_models"])
    receipt = ComminglingReceipt.parse(wire,expected_scope=wire["scope"],directory=tmp_path)
    use, = uses
    fmts = [(str(q),BF+f"_R{q}") for q in (768,1024)]
    sizes = {(use.module,fmt): sum(len(pack_fused([(m.rsplit(".",1)[-1],256,bytes(blobs[m,fmt]))]))
                                   for m in use.members) for _,fmt in fmts}
    times = {(D, use.operator):100, (D, "1024/"+use.module):101}
    menu = compose_routed_moe_mixed_options(receipt,uses,losses,blobs,granularity="per_expert",
                                            wire_bytes=sizes,isolated_phase_ms=times)
    # Uniform-by-expert mixed projections must survive separately from the class launch.
    def classes(option):
        values = [option.assignment[m] for m in use.members]
        return 1 if values[:3] == values[3:] else 2
    assert {classes(o) for o in menu.options} == {1,2}
    built = build_physical_schedule(single_topology(use),receipt,losses,sizes,times,
        candidate_formats=fmts,byte_scope="frames",mixed_specs={0:RoutedMixedSpec("per_expert")},role_blob_bytes=blobs)
    inputs = dict(schedule=write_physical_schedule(built,tmp_path/"both"),receipt=pin(tmp_path,"both-receipt",wire),
                  expected_scope=wire["scope"],workload=decode_workload(),caps=WorkloadCaps(None,None,None,None),
                  objective="decode_ms",goal="frontier")
    result = solve_and_publish_v2(**inputs)
    assert result["status"] == "complete"
    launches = {tuple(point["breakdown"]["blocks"][0]["entry"][0]) for point in result["points"]
                if len(set(point["assignment"].values())) > 1}
    assert launches == {routed_class_launch_pair("value",uniform=is_uniform) for is_uniform in (True, False)}


def test_exact_mixed_capture_agrees_with_dispatch_and_isolated_timing(tmp_path):
    raw, uses, losses, blobs = dense_case(tmp_path)
    use, = uses
    key = "mixed/" + use.module
    exact_op = dict(raw["scope"]["operators"][use.operator], reference_rungs=[1024,1088])
    raw["scope"]["operators"][key] = exact_op
    for name, n in (("fixed.scale",3),("tessera_native.roles.0.words",10),("tessera_native.roles.1.words",15)):
        raw["resident_inventory"].append(backing(key,use.module,name,n))
    receipt, _ = seal(tmp_path,raw)
    frames = {(use.module,BF+f"_R{q}"): n for q,n in ((1024,84),(1088,94))}
    times = {(D,use.operator):10,(D,"1088/"+use.module):13,(D,key):12}
    kwargs = dict(candidate_formats=[(str(q),BF+f"_R{q}") for q in (1024,1088)], byte_scope="frames",
                  mixed_specs={0:DenseMixedSpec(use.members)}, role_blob_bytes=blobs)
    topo = single_topology(use)
    built = build_physical_schedule(topo,receipt,losses,frames,times,**kwargs)
    choice, = [o for o in built.schedule["blocks"][0] if o["assignment"] == dict(gate=BF+"_R1024",up=BF+"_R1088")]
    assert choice["phase_ms"] == {D:"12"}
    with pytest.raises(ValueError, match="exact capture timing"):
        build_physical_schedule(topo,receipt,losses,frames,times | {(D,key):91},**kwargs)
    # Equal losses let the 11-tick reversed assignment dominate this 12-tick tuple.
    tied = {member: dict.fromkeys(prices, 0) for member, prices in losses.items()}
    pruned = build_physical_schedule(topo, receipt, tied, frames, times, **kwargs)
    assert choice["assignment"] not in [o["assignment"] for o in pruned.schedule["blocks"][0]]
    with pytest.raises(ValueError, match="exact capture timing"):
        build_physical_schedule(topo, receipt, tied, frames, times | {(D, key): 1}, **kwargs)
    # Reordering role_order in the exact capture must still reconcile before pruning.
    reordered = dict(raw)
    reordered["scope"] = dict(raw["scope"], operators=dict(raw["scope"]["operators"], **{
        key: dict(exact_op, role_order=["up", "gate"], reference_rungs=[1088, 1024])}))
    reordered_receipt, reordered_ref = seal(tmp_path, reordered)
    with pytest.raises(ValueError, match="exact capture timing"):
        build_physical_schedule(topo, reordered_receipt, tied, frames, times | {(D, key): 1}, **kwargs)
    # Measured whole-tuple resolves a sole permuted capture and rejects conflicting duplicate captures.
    measured_spec = DenseMixedSpec(use.members, measured_tuples=((1024, 1024), (1024, 1088)))
    sole_built = build_physical_schedule(topo, reordered_receipt, tied, frames, times | {(D, key): 1},
        candidate_formats=kwargs["candidate_formats"], byte_scope="frames", mixed_specs={0: measured_spec},
        role_blob_bytes=blobs)
    sole_doc = solve_and_publish_v2(receipt=reordered_ref, expected_scope=reordered["scope"],
        schedule=write_physical_schedule(sole_built, tmp_path / "sole-measured"), workload=decode_workload(),
        caps=WorkloadCaps(None, None, None, 1), objective="decode_ms")
    assert sole_doc["status"] == "complete" and sole_doc["points"][0]["phase_ticks"] == [1]
    dup = dict(reordered)
    dup["scope"] = dict(reordered["scope"], operators=dict(reordered["scope"]["operators"], **{"canon/" + use.module: exact_op}))
    dup["resident_inventory"] = list(reordered["resident_inventory"]) + [
        backing("canon/" + use.module, use.module, name, n)
        for name, n in (("fixed.scale", 3), ("tessera_native.roles.0.words", 10), ("tessera_native.roles.1.words", 15))
    ]
    dup_receipt, _ = seal(tmp_path, dup)
    with pytest.raises(ValueError, match="timing differs"):
        build_physical_schedule(topo, dup_receipt, tied, frames, times | {(D, key): 1, (D, "canon/" + use.module): 12},
            candidate_formats=kwargs["candidate_formats"], byte_scope="frames", mixed_specs={0: measured_spec},
            role_blob_bytes=blobs)
    # Single-token measured mixed decode must reject zero elapsed time just like uniform decode.
    with pytest.raises(ValueError, match="decode timing must be positive"):
        build_physical_schedule(topo, reordered_receipt, tied, frames, times | {(D, key): 0},
            candidate_formats=kwargs["candidate_formats"], byte_scope="frames", mixed_specs={0: measured_spec},
            role_blob_bytes=blobs)
    # Qualified role names on an exact capture must still match short reference role_order before pruning,
    # while a foreign layer's qualified uniform anchor must be rejected even when the reference uses short names.
    mlp = "model.layers.0.mlp"
    short_roles = ("gate_proj", "up_proj")
    full_roles = tuple(f"{mlp}.{r}" for r in short_roles)
    q_raw, q_uses, q_losses, q_blobs = dense_case(tmp_path, full_roles, mlp + ".gate_up_proj")
    for op_row_item in q_raw["scope"]["operators"].values():
        op_row_item["role_order"] = list(short_roles)
    q_key = "actual/" + q_uses[0].module
    q_raw["scope"]["operators"][q_key] = dict(q_raw["scope"]["operators"][q_uses[0].operator],
                                              role_order=list(full_roles[::-1]), reference_rungs=[1088, 1024])
    q_raw["resident_inventory"].extend(
        backing(q_key, q_uses[0].module, name, n)
        for name, n in (("fixed.scale", 3), ("tessera_native.roles.0.words", 15), ("tessera_native.roles.1.words", 10))
    )
    q_receipt, _ = seal(tmp_path, q_raw)
    q_tied = {m: dict.fromkeys(row, 0) for m, row in q_losses.items()}
    with pytest.raises(ValueError, match="exact capture timing"):
        build_physical_schedule(single_topology(q_uses[0]), q_receipt, q_tied, dense_catalog(q_uses, q_blobs, short_roles),
            dense_times(q_uses) | {(D, q_key): 1}, candidate_formats=kwargs["candidate_formats"],
            byte_scope="frames", mixed_specs={0: DenseMixedSpec(short_roles)}, role_blob_bytes=q_blobs)
    f_raw, f_uses, f_losses, f_blobs = dense_case(tmp_path, full_roles, mlp + ".gate_up_proj")
    f_raw["scope"]["operators"][f_uses[0].operator]["role_order"] = list(short_roles)
    f_raw["scope"]["operators"]["1088/" + f_uses[0].module]["role_order"] = [f"model.layers.1.mlp.{r}" for r in short_roles]
    f_receipt, _ = seal(tmp_path, f_raw)
    with pytest.raises(ValueError, match="missing uniform census"):
        build_physical_schedule(single_topology(f_uses[0]), f_receipt, f_losses, dense_catalog(f_uses, f_blobs, short_roles),
            dense_times(f_uses), candidate_formats=kwargs["candidate_formats"],
            byte_scope="frames", mixed_specs={0: DenseMixedSpec(short_roles)}, role_blob_bytes=f_blobs)
    # Even when both topology members and reference role_order are short, a foreign layer's qualified anchor is rejected.
    s_raw, s_uses, s_losses, s_blobs = dense_case(tmp_path, short_roles, mlp + ".gate_up_proj")
    s_raw["scope"]["operators"]["1088/" + s_uses[0].module]["role_order"] = [f"model.layers.1.mlp.{r}" for r in short_roles]
    s_receipt, _ = seal(tmp_path, s_raw)
    with pytest.raises(ValueError, match="missing uniform census"):
        build_physical_schedule(single_topology(s_uses[0]), s_receipt, s_losses, dense_catalog(s_uses, s_blobs, short_roles),
            dense_times(s_uses), candidate_formats=kwargs["candidate_formats"],
            byte_scope="frames", mixed_specs={0: DenseMixedSpec(short_roles)}, role_blob_bytes=s_blobs)
    # Direct solver binding must reject zero-tick single-token decode for modeled and split-reader measured blocks.
    from prismaquant.pact_v2_block import BlockOption
    zero_modeled = BlockOption.from_json(choice | {"phase_ms": {D: "0"}})
    refused_mod = one_block(tmp_path, reordered_ref.read_json(), zero_modeled).run(caps=WorkloadCaps(None, None, None, 0))
    assert refused_mod["status"] == "coverage_error" and "decode timing must be positive" in refused_mod["first_refusal"]
    split_raw, split_uses, _, _ = dense_case(tmp_path, ("gate", "up"), "layer.0.mlp")
    base_op = split_raw["scope"]["operators"][split_uses[0].operator]
    split_raw["scope"]["operators"] = {
        "r0": dict(base_op, modules=["m0"], role_order=["gate"], role_rows=[256], reference_rungs=[1024]),
        "r1": dict(base_op, modules=["m1"], role_order=["up"], role_rows=[256], reference_rungs=[1088]),
    }
    split_raw["resident_inventory"] = [backing("r0", "m0", "w", 10), backing("r1", "m1", "w", 11)]
    split_raw["fused_models"] = []
    _, split_ref = seal(tmp_path, split_raw)
    split_opt = BlockOption(
        {"gate": BF + "_R1024", "up": BF + "_R1088"}, 0, 20, {D: "0"},
        (OperatorUse("r0", "m0", ("gate",)), OperatorUse("r1", "m1", ("up",))),
        (21,), (0,), (0,), time_source="measured_whole_tuple",
    )
    refused_split = one_block(tmp_path, split_ref.read_json(), split_opt).run(caps=WorkloadCaps(None, None, None, 0))
    assert refused_split["status"] == "coverage_error" and "decode timing must be positive" in refused_split["first_refusal"]
    infeasible_split = one_block(tmp_path, split_ref.read_json(), replace(split_opt, phase_ms={D: "1"})).run(caps=WorkloadCaps(None, None, None, 0))
    assert infeasible_split["status"] == "infeasible"
    # Split-reader measured_whole_tuple must also reject swapped members and foreign-layer role_order.
    swapped_split = replace(
        split_opt, assignment={"gate": BF + "_R1088", "up": BF + "_R1024"}, phase_ms={D: "1"},
        operators=(OperatorUse("r0", "m0", ("up",)), OperatorUse("r1", "m1", ("gate",))),
    )
    refused_swap = one_block(tmp_path, split_ref.read_json(), swapped_split).run(caps=WorkloadCaps(None, (21,), None, 1))
    assert refused_swap["status"] == "coverage_error" and "member order differs" in refused_swap["first_refusal"]
    # Mixed split readers with time_source="isolated" must also validate member ownership.
    iso_raw = dict(split_raw, site_rows=[dict(
        phase=D, site="physical_input", readers=["r0", "r1"], aliases=["shared", "shared"],
        observation=split_raw["checkpoint_rows"][0]["observation"],
    )])
    _, iso_ref = seal(tmp_path, iso_raw)
    swapped_iso = replace(swapped_split, time_source="isolated",
                          sites={D: (("physical_input", ("r0", "r1"), ("shared", "shared")),)})
    refused_iso_swap = one_block(tmp_path, iso_ref.read_json(), swapped_iso).run(caps=WorkloadCaps(None, (21,), None, 1))
    assert refused_iso_swap["status"] == "coverage_error" and "member order differs" in refused_iso_swap["first_refusal"]
    foreign_split_raw = dict(split_raw)
    foreign_split_raw["scope"] = dict(split_raw["scope"], operators={
        "r0": dict(split_raw["scope"]["operators"]["r0"], modules=["model.layers.0.mlp.gate_proj"], role_order=["model.layers.1.mlp.gate_proj"]),
        "r1": dict(split_raw["scope"]["operators"]["r1"], modules=["model.layers.0.mlp.up_proj"], role_order=["model.layers.1.mlp.up_proj"]),
    })
    foreign_split_raw["resident_inventory"] = [
        backing("r0", "model.layers.0.mlp.gate_proj", "w", 10),
        backing("r1", "model.layers.0.mlp.up_proj", "w", 11),
    ]
    _, foreign_split_ref = seal(tmp_path, foreign_split_raw)
    foreign_opt = BlockOption(
        {"model.layers.0.mlp.gate_proj": BF + "_R1024", "model.layers.0.mlp.up_proj": BF + "_R1088"}, 0, 20, {D: "1"},
        (OperatorUse("r0", "model.layers.0.mlp.gate_proj", ("model.layers.0.mlp.gate_proj",)),
         OperatorUse("r1", "model.layers.0.mlp.up_proj", ("model.layers.0.mlp.up_proj",))),
        (21,), (0,), (0,), time_source="measured_whole_tuple",
    )
    refused_foreign_split = one_block(tmp_path, foreign_split_ref.read_json(), foreign_opt).run(caps=WorkloadCaps(None, (21,), None, 1))
    assert refused_foreign_split["status"] == "coverage_error" and "member order differs" in refused_foreign_split["first_refusal"]
    for reference in (times | {(D,use.operator):20}, {k:v for k,v in times.items() if k != (D,use.operator)}):
        with pytest.raises(ValueError, match="reference timing"):
            build_physical_schedule(topo, receipt, tied, frames, reference, **kwargs)
    exact_op["launches"] = {D: ["other", "decoder"]}
    wrong, ref = seal(tmp_path,raw)
    with pytest.raises(ValueError, match="exact capture dispatch"):
        build_physical_schedule(topo,wrong,losses,frames,times,**kwargs)
    from prismaquant.pact_v2_block import BlockOption
    doc = one_block(tmp_path,ref.read_json(),BlockOption.from_json(choice)).run(caps=WorkloadCaps(None,None,None,None))
    assert doc["status"] == "coverage_error" and "exact capture dispatch" in doc["first_refusal"]


def test_exact_mixed_capture_cannot_change_shared_storage_identity(tmp_path):
    raw, uses, losses, blobs = dense_case(tmp_path)
    use, = uses
    module = use.module
    fixed, mixed = "fixed", "exact/"+module
    ops = raw["scope"]["operators"]
    ops[fixed] = op_row(BF,fixed,("weight",),(1024,)) | {"launches":dict(ops[use.operator]["launches"])}
    ops[mixed] = dict(ops[use.operator],reference_rungs=(1024,1088))
    rows = raw["resident_inventory"]
    rows[:] = [r for r in rows if not r["backing"].endswith("/fixed.scale")]
    owners = [(f"{q}/{module}",module,"fixed.scale") for q in (1024,1088)]
    shared = dict(census_row(0,"table",3,[*owners,(fixed,fixed,"table"),(mixed,module,"fixed.scale")]),evidence="resident_tensors")
    rows.extend([shared, backing(mixed,module,"tessera_native.roles.0.words",10),
                 backing(mixed,module,"tessera_native.roles.1.words",15)])
    receipt, ref = seal(tmp_path,raw)
    frames, times = dense_catalog(uses, blobs), dense_times(uses)
    menu = compose_dense_mixed_options(receipt,uses,losses,blobs,role_names=use.members,
                                       wire_bytes=frames,isolated_phase_ms=times | {(D,mixed):12})
    option, = [o for o in menu.options if o.assignment["up"] == BF+"_R1088"]
    def solve(wire):
        return one_block(tmp_path,wire,option,fixed_resident=(3,),fixed_families=(BF,),fixed_owners=((fixed,fixed),)).run(
            caps=WorkloadCaps(None,(28,),None,None))
    assert solve(ref.read_json())["points"][0]["resident_by_rank"] == [28]
    shared["owners"].pop()
    rows.append(backing(mixed,module,"fixed.scale",3))
    bad,ref = seal(tmp_path,raw)
    assert bad.resident_bytes_by_rank(phase=D,selected=[(mixed,module)]) == (28,)
    assert bad.resident_bytes_by_rank(phase=D,selected=[(mixed,module),(fixed,fixed)]) == (31,)
    refused = solve(ref.read_json())
    assert refused["status"] == "coverage_error" and "shared backing differs on exact capture" in refused["first_refusal"]
    with pytest.raises(ValueError,match="shared backing differs on exact capture"):
        compose_dense_mixed_options(bad,uses,losses,blobs,role_names=use.members,
                                    wire_bytes=frames,isolated_phase_ms=times | {(D,mixed):12})


@pytest.mark.parametrize("library", ["value","e4m3","e4m3mma"])
def test_producer_metadata_matches_window_dispatch(library):
    from prismaquant.commingling_receipt import _routed_library
    from tessera.metadata import BF16_ACTIVATION_CONTRACT, FP8_ACTIVATION_CONTRACT
    contract = BF16_ACTIVATION_CONTRACT if library == "value" else FP8_ACTIVATION_CONTRACT
    for uniform in (True, False):
        pair = routed_class_launch_pair(library, uniform=uniform)
        assert _routed_library(pair, contract, uniform=uniform) == library
        with pytest.raises(ValueError, match="launch pair"):
            _routed_library(pair, contract, uniform=not uniform)


@pytest.mark.parametrize("family", [FP4, FP8, BF])
def test_routed_projection_anchors_bind_and_replay(tmp_path, family):
    receipt, ref, uses, losses, blobs, resident = routed_case(tmp_path, family, 2, False)
    use, = uses
    op = receipt.scope.operators[use.operator]
    low, high = (op.candidate(q) for q in (768, 1024))
    frames = {(use.module, fmt): sum(len(pack_fused([(m.rsplit(".", 1)[-1], 256, bytes(blobs[m, fmt]))]))
                                      for m in use.members) for fmt in (low, high)}
    assert [frames[use.module, fmt] for fmt in (low, high)] == [212, 218]
    times = {(D, use.operator): 100, (D, "1024/" + use.module): 101}
    topology = single_topology(use)
    uniform = [("768", low)]
    def build(catalog=frames, parts=blobs, timings=times):
        return build_physical_schedule(topology, receipt, losses, catalog, timings, candidate_formats=uniform,
            mixed_specs={0: RoutedMixedSpec("per_projection")}, role_blob_bytes=parts, byte_scope="frames")

    built = build()
    cfg = pin(tmp_path, "routed-input", dict(expected_scope=ref.read_json()["scope"], topology=asdict(topology),
        b2_losses=losses, wire_bytes=nested(frames), isolated_phase_ms=nested(times), role_blob_bytes=nested(blobs),
        candidate_formats=uniform, byte_scope="frames", mixed_specs={"0": {"kind":"routed_mixed", "granularity":"per_projection"}}))
    price_in_fresh_process(tmp_path, ref, cfg, built.raw_bytes)
    with pytest.raises(ValueError, match="wire catalog"):
        build(parts=dict.fromkeys(blobs, 1))
    with pytest.raises(ValueError, match="missing uniform wire catalog"):
        build(catalog={(use.module, low): 212})
    with pytest.raises(ValueError, match="reference timing"):
        build(timings=times | {(D, use.operator): 200})
    with pytest.raises(ValueError, match="missing reference timing"):
        build(timings={(D, "1024/" + use.module): 101})
    with pytest.raises(ValueError, match="exact capture timing"):
        build(timings=times | {(D, "1024/" + use.module): 99})
    inputs = dict(receipt=ref, expected_scope=ref.read_json()["scope"],
                  schedule=write_physical_schedule(built, tmp_path/"schedule"), workload=decode_workload(),
                  caps=WorkloadCaps(214, None, None, 98), objective="decode_ms")
    doc = solve_and_publish_v2(**inputs)
    assert doc["status"] == "complete", doc
    point, = doc["points"]
    assert point["assignment"] == {m: high if m.endswith("down_proj") else low for m in use.members}
    assert (point["wire_bytes"], point["resident_by_rank"], point["phase_ticks"]) == (214, [resident([(768,1024)]*2)], [98])
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    assert len(replay_pareto_v2(doc, raw, bytes_sha256hex(raw), point_id=None, **inputs)) == 1


@pytest.mark.parametrize(("family", "contract", "rungs"), [
    (BF, "bf16_unquantized", (3072, 3584)), (FP8, FP8_T2, (768, 1088)),
    (FP4, NVFP4_T2, (896, 1024)), (FP4, "e2m1_group16_ue4m3_static", (640, 832)),
])
def test_dense_bracket_residency_matches_exporter(family, contract, rungs):
    from types import SimpleNamespace
    from tessera.metadata import TESSERA_BF16, TESSERA_FP8, TESSERA_NVFP4
    from tessera.serving_parts import dense_resident_bytes_resident_mode
    from prismaquant.pact_v2_mixed_domain import _dense_window_bytes

    rows = (544, 96)
    op = SimpleNamespace(family=family, activation_contract=contract, structure="dense", role_rows=rows, columns=256)
    native = {BF: TESSERA_BF16, FP8: TESSERA_FP8, FP4: TESSERA_NVFP4}[family]
    arity = 2 if family == FP4 else 1
    roles = []
    for q, count in zip(rungs, rows):
        rate, extra = divmod(q * arity, 256)
        roles.append(dict(rows=count, cols=256, rates=[rate]*(256-extra)+[rate+1]*extra,
                          window_bits=14, tile_rows=512, arity=arity, half=16))
    expected = dense_resident_bytes_resident_mode(native, sum(rows), 256, native_roles=roles, activation_contract=contract)
    assert _dense_window_bytes(op, rungs) == expected
