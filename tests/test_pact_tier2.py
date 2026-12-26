"""PACT proposal oracles. Each test uses one CPU and less than 2 GiB."""
from copy import deepcopy
from hashlib import sha256
from itertools import combinations, product
from math import exp

import pytest
from tessera.expert_classes import normalize_expert_metadata

from prismaquant.activation_operators import FP8_T2, NVFP4_T2, candidate_format, resolve_activation_contract
from prismaquant.pact_continuous_surface import (
    B2Curve, Choice, continuous_domain, pact_rate_domain, plan_ondemand_wire_targets, sparse_pact_anchors, water_fill,
)
from prismaquant.pact_expert_classes import RoutedStorage, _routed_rates, partition_experts
from prismaquant.pact_stage2_affine import AffineLatency, affine_observation, replay_affine_prices
from prismaquant.tessera_runtime_contract import installed_runtime_snapshot

BF = "TESSERA_BF16_K1"
FP4 = "TESSERA_E2M1_K2"
FP8 = "TESSERA_E4M3_K1"


def curve(name, values, *, structure="dense", family=BF, activation=None):
    activation = resolve_activation_contract(family, activation)
    rows = {candidate_format(f"{family}_R{q}",activation): {"b2":v, "shape":[512,512]} for q,v in values.items()}
    return B2Curve.fit(name, family, structure, activation, rows)


@pytest.mark.parametrize("family,expected", [(BF,(256,3584)),(FP8,(256,2048)),(FP4,(128,1024))])
def test_contract_band_and_sparse_anchor_knees(family, expected):
    d = continuous_domain(family, "dense", resolve_activation_contract(family))
    assert (d.rates[0],d.rates[-1]) == expected
    assert d.rates == tuple(range(expected[0],expected[1]+1,16))
    q = sparse_pact_anchors(d)
    assert (q[0], q[-1]) == expected
    expected_anchors = {BF:(256,384,512,640,768,896,1024,1536,2048,2816,3584),
                        FP8:(256,384,512,640,768,896,1024,1408,1792,2048),
                        FP4:(128,256,384,512,640,768,896,1024)}
    assert q == expected_anchors[family]
    assert {256,384,512,640} <= set(q)
    restricted = {r for r in d.rates if 784 <= r <= 1264}
    subset = sparse_pact_anchors(d,qualified_rates=restricted)
    assert (subset[0], subset[-1]) == (min(restricted), max(restricted))
    assert set(subset) <= restricted
    if family == BF:
        assert sparse_pact_anchors(d, qualified_rates=range(2080, 2305)) == (2080, 2192, 2304)


def test_band_follows_future_rule_and_exclusions():
    entry = deepcopy(installed_runtime_snapshot().published_formats[BF])
    rule = entry["allowable_rungs"]
    rule["range_q256"][1] = 4096
    rule["run_tables"].extend([[14,15],[15],[15,16],[16]])
    rule["excluded_q256"] = [816]
    d = pact_rate_domain(entry, "dense", resolve_activation_contract(BF))
    assert d.rates[-1] == sparse_pact_anchors(d)[-1] == 4096 and 816 not in d.rates
    fp8 = continuous_domain(FP8,"routed_moe",FP8_T2)
    assert sparse_pact_anchors(fp8) == fp8.rates == (512, 768, 1024, 1280)
    # This pin includes Tessera #2906; both dense and routed E2M1 admit R128.
    assert continuous_domain(FP4, "routed_moe", NVFP4_T2).rates[0] == 128


def test_alphabet_floor_kkt_and_raw_observation():
    values = {q: 0.25 + 8*exp(-(q-256)/64) for q in (256,512,1024)}
    c = curve("q", values)
    assert c.prediction(400) == pytest.approx(.25+8*exp(-144/64))
    assert c.kkt_rate(8/64*exp(-144/64)) == pytest.approx(400)
    assert c.selection(400)["provenance"] == "interpolated" and c.selection(400)["measured_b2"] is None
    assert c.selection(512)["measured_b2"] == values[512]
    with pytest.raises(ValueError, match="outside"):
        c.prediction(1040)


def test_noisy_and_zero_routed_b2():
    c = curve("e", {512:1e-8, 640:3e-9, 768:3.5e-9, 896:2e-9}, structure="routed_moe")
    pred = [c.prediction(q) for q in c.rates if q not in (640, 768)]
    assert (c.prediction(640), c.prediction(768)) == (3e-9, 3.5e-9)
    assert pred[0] > pred[-1] and all(x >= y >= 0 for x,y in zip(pred,pred[1:]))
    assert c.selection(768)["measured_b2"] == 3.5e-9 and c.selection(640)["provenance"] == "measured"
    z = curve("unused",{512:0,768:0},structure="routed_moe")
    assert z.prediction(640) == 0 and z.kkt_rate(0) == 512


def put_wire(directory, name, data):
    (directory / name).write_bytes(data)
    digest = sha256(data).hexdigest()
    return dict(rel_path=name, source_wire_sha256=digest, blob_sha256=digest, blob_bytes=len(data))


def test_byte_and_latency_caps_and_winning_wire_union(tmp_path):
    menus = {unit:[Choice({unit:f"{BF}_R{q}"}, loss, size, ms) for q,loss,size,ms in choices]
             for unit,choices in {"q":[(512,9,20,1),(528,4,30,2),(544,2,40,3)],
                                  "k":[(512,8,10,1),(528,2,20,3)]}.items()}
    ref = water_fill(menus,50)
    assert [ref[u].assignments[u] for u in ("q","k")] == [f"{BF}_R528",f"{BF}_R528"]
    assert sum(c.resident_bytes for c in ref.values()) == 50
    fast = water_fill(menus,50,latency_budget_ms=4)
    assert [fast[u].assignments[u] for u in ("q","k")] == [f"{BF}_R544",f"{BF}_R512"]
    targets = plan_ondemand_wire_targets([c.assignments for m in (ref,fast,ref) for c in m.values()],
                                         {f"{BF}_R512":{"k":put_wire(tmp_path,"k",b"k")},
                                          f"{BF}_R528":{"q":put_wire(tmp_path,"q",b"q")}},directory=tmp_path)
    assert targets == [("k",BF,528),("q",BF,544)]
    with pytest.raises(ValueError,match="infeasible"):
        water_fill(menus,29)


def test_scaled_anchors_retain_recipe_and_wire_targets(tmp_path):
    from prismaquant.commingling_receipt import ScaleRung

    low, high = f"{FP4}_R256_S256@{NVFP4_T2}", f"{FP4}_R768_S16@{NVFP4_T2}"
    rows = {low:dict(b2=10, shape=[256,256]), high:dict(b2=1, shape=[256,256])}
    curve = B2Curve.fit("u", FP4, "dense", NVFP4_T2, rows)
    assert [curve.selection(q)["format"] for q in curve.rates] == [low, high]
    aliases = [{"u":f} for f in (low, low.split("@")[0], low.replace("S256", "S16"))]
    assert plan_ondemand_wire_targets(aliases, {}, directory=tmp_path) == [("u",FP4,256,16), ("u",FP4,256,256)]
    storage = RoutedStorage(FP4, NVFP4_T2, "sm_121", None, 256, 256, (("a"*64,)*3,))
    q = ScaleRung(512, 256)
    assert storage.parts([(q,q)])[0] == storage.parts([(512,512)])[0] - 3 * 1920


def test_partition_separates_channel_from_mx():
    from tessera.metadata import REGDIRECT_LIBRARY

    low, high = (f"{FP8}_R{s}@{FP8_T2}" for s in ("768", "1024_S32"))
    storage = RoutedStorage(FP8, FP8_T2, "sm_121", REGDIRECT_LIBRARY, 256, 256, (("a"*64,)*3,)*2,
                            scale_groups=((1024, 32),))
    curves = {unit: B2Curve.fit(unit, FP8, "routed_moe", FP8_T2, {
        low:dict(b2=10 if i < 3 else 1, shape=[256,256]), high:dict(b2=0, shape=[256,256])})
        for i, unit in enumerate(tuple(experts())[:6])}
    for price, fmt in ((0, high), (1, low)):
        choice = partition_experts(curves, storage, max_classes=2, byte_price=price).choice
        assert choice.assignments == dict.fromkeys(curves, fmt)


def experts():
    curves = {}
    for e, weight in enumerate((8.,1.,16.,2.)):
        for p, mult in (("gate_proj",.9),("up_proj",.8),("down_proj",.35)):
            n = f"a.experts.{e}.{p}"
            curves[n] = curve(n, {512:weight*mult,528:weight*mult/2,544:weight*mult/4},structure="routed_moe")
    return curves


@pytest.mark.parametrize("k",[1,2,3,4])
def test_class_dp_matches_exhaustive_partition_and_producer(k):
    curves = experts()
    storage = RoutedStorage(BF,resolve_activation_contract(BF),"sm_121","value",512,512,(("a"*64,)*3,)*4)
    price = 0.0006
    selected = partition_experts(curves,storage,max_classes=k,byte_price=price)
    metadata = selected.metadata
    ids = metadata["expert_ids"]
    groups = {"w13":[], "w2":[]}
    def fmt_q(e,p):
        return int(selected.choice.assignments[f"a.experts.{e}.{p}"].split("_R")[1])
    for e in ids:
        gate,up,down = [fmt_q(e,p) for p in ("gate_proj","up_proj","down_proj")]
        assert gate == up
        groups["w13"].append([gate,up])
        groups["w2"].append([down])
    assert normalize_expert_metadata(ids,metadata["expert_classes"],groups) == metadata
    # Exhaust all cuts and rung pairs. The inverse map is independent of class count.
    from tessera.resident_pricing import lut_stack_resident_bytes
    from tessera.table_plan import routed_table_plan
    samples = [512,528,544]
    def native_size(profiles):
        layouts = [dict(rows=512,cols=512,rates=(q//256,)*(512-(q%256)*2)+(q//256+1,)*((q%256)*2),
                        projection=p,expert=e,window_bits=14,table_sha256="a"*64)
                   for e,(a,b) in enumerate(profiles) for p,q in zip(("gate_proj","up_proj","down_proj"),(a,a,b))]
        return sum(lut_stack_resident_bytes("TESSERA_BF16",4,layouts,
                                            tile_rows=512,table_element_bytes=2,table_plan=routed_table_plan))
    chosen = [(fmt_q(e,"up_proj"),fmt_q(e,"down_proj")) for e in range(4)]
    assert selected.choice.resident_bytes == native_size(chosen)
    base = native_size([(512,512)]*4)
    best = float("inf")
    for count in range(1,k+1):
        for cuts in combinations(range(1,4),count-1):
            for pairs in product(product(samples,repeat=2),repeat=count):
                profiles = [None]*4
                for a,b,pair in zip((0,*cuts),(*cuts,4),pairs):
                    for e in (1,3,0,2)[a:b]:
                        profiles[e] = pair
                size = base + sum((2*(a-512)+b-512)*128 for a,b in profiles)
                loss = sum(w*(1.7*2**(-(a-512)/16)+.35*2**(-(b-512)/16))
                           for w,(a,b) in zip((8.,1.,16.,2.),profiles))
                best = min(best,loss+price*size)
    assert selected.choice.b2 + price*selected.choice.resident_bytes == pytest.approx(best)
    from prismaquant.pact_expert_classes import prepare_expert_partition
    from prismaquant.pact_release_schedule import measured_class_count
    partition, relaxed = prepare_expert_partition(curves, storage, max_classes=k, with_relaxation=True)
    assert relaxed(price) <= best + 1e-10
    assert measured_class_count(tuple(curves), tuple(selected.choice.assignments[u] for u in curves)) <= k
    uniform, exact_size, _ = partition(1e6)
    assert len(set(map(tuple, uniform))) == 1 and exact_size == native_size(list(map(tuple, uniform.tolist())))


def test_rdna_refuses_multiple_classes_and_unknown_expert_population():
    from dataclasses import replace
    st = RoutedStorage(FP4,NVFP4_T2,"gfx1201",None,512,512,(("a"*64,)*3,)*4)
    with pytest.raises(ValueError,match="multi-class"):
        partition_experts(experts(),st,max_classes=2,byte_price=0)
    with pytest.raises(ValueError,match="expert"):
        partition_experts(dict(list(experts().items())[1:]),replace(st,platform="sm_121"),max_classes=1,byte_price=0)


def test_affine_uniform_qwen4_measured_provenance_and_refusals():
    # v86-optb/stage2/joined-opta isolated.json, layer 0 linear_attn.out_proj, decode.
    measured = [0.033850000239908695,0.03630800126120448,0.04609600058756769]
    pins = ["93d2155b68e594f4fec044538823d14d005b5c6ad6f0d0f7f1348ae1e47774da",
            "6374eb1c8aef31a474a3a719d30935b5da8b4c4ded9860ed13df534f3c60b6ef",
            "bc0e6872454d62805337464d5aca63099515872a7356498a144139a5fa05e444"]
    anchors = [dict(q256=q,ms=m,ci95_halfwidth_ms=0.,trials_sha256=[p]) for q,m,p in zip((512,640,768),measured,pins)]
    cell = dict(family=FP4,activation_contract=NVFP4_T2,phase="decode",structure="dense",
                launch=["tessera::fused_window_dense_e2m1_t2","native_fused_window_dense_e2m1_t2"],
                scope_sha256="1"*64,module="model.layers.0.linear_attn.out_proj")
    fit = lambda rows,tol: AffineLatency.fit(cell,rows,abs_tol_ms=tol,rel_tol=0.,ci_scale=1.)
    model = fit(anchors,.004)
    row = model.price(704)
    assert row["latency_source"] == "affine_verified" and row["trials_sha256"] == pins
    assert row["latency_ms"] == pytest.approx(sum(measured)/3+(measured[2]-measured[0])/4)
    assert row["max_held_out_residual_ms"] == pytest.approx(.00366499915)
    assert model.price(640)["latency_ms"] == measured[1] and model.price(640)["latency_source"] == "measured"
    with pytest.raises(ValueError,match="outside"):
        model.price(784)
    with pytest.raises(ValueError,match="held-out"):
        fit(anchors,.003)
    with pytest.raises(ValueError,match="interior"):
        fit(anchors[::2],1)
    with pytest.raises(ValueError,match="negative"):
        fit([a|{"ms":10-i} for i,a in enumerate(anchors)],0)
    assert fit([a|{"ms":1+i} for i,a in enumerate(anchors)],0).price(704)["latency_ms"] == 2.5


@pytest.mark.parametrize("currency", ["pact_v2_b2", "b2"])
def test_noisy_pact_legacy_surface_retains_probe_values_and_refuses_off_grid(currency):
    from prismaquant.tessera_rate_surface import TesseraRateSurface

    s = TesseraRateSurface("expert", BF, "routed_moe", currency, (512,640,768,896),
                           (1e-8,3e-9,3.5e-9,2e-9), (0.,)*4)
    assert s.predict(640) == 3e-9 and s.predict(768) == 3.5e-9
    assert s.predict(656) >= s.predict(672) >= s.predict(688) >= s.predict(896)
    with pytest.raises(ValueError,match="grid"):
        s.predict(655)
    with pytest.raises(ValueError,match="stderr"):
        TesseraRateSurface("e",BF,"dense","b",(512,768),(1.,.5),(0.,-1.))


def acquisition_receipt(operators, backings):
    from types import SimpleNamespace
    from prismaquant.commingling_receipt import ComminglingReceipt, ResidentInventoryRow, TensorOwner

    scope = SimpleNamespace(tensor_parallel=1, operators=operators, phases={"decode": None}, digest=lambda: "a"*64)
    inventory = tuple(ResidentInventoryRow(0, str(i), size, tuple(TensorOwner(*o) for o in owners), "census")
                      for i, (size, owners) in enumerate(backings))
    return ComminglingReceipt("fixture", scope, 1, {}, (), (), (), (), "resident_tensors", inventory)


@pytest.mark.parametrize("only_anchors",[False,True])
def test_qwen4_sliced_dense_proposal_reconciles_real_rank_bytes(tmp_path, only_anchors):
    from types import SimpleNamespace
    from prismaquant.commingling_receipt import OperatorScope
    from prismaquant.pact_continuous_campaign import continuous_proposals
    from prismaquant.pact_campaign_roles import dense_source_slices

    name = "model.layers.0.linear_attn.in_proj_qkvz"
    units = tuple(f"model.layers.0.linear_attn.{role}" for role in ("in_proj_qkv","in_proj_z"))
    fmt = lambda q: candidate_format(f"{FP4}_R{q}", NVFP4_T2)
    lane = ("tessera::fused_window_dense_e2m1_t2","native_fused_window_dense_e2m1_t2")
    op = OperatorScope(0,(name,),FP4,"dense",NVFP4_T2,units,(8192,4096),2048,(512,512),name,{"decode":lane},NVFP4_T2)
    from dataclasses import replace
    operators = {f"{fmt(q)}/{name}": replace(op, reference_rungs=(q,q)) for q in (512,640)}
    operators["stock"] = SimpleNamespace(rank=0, modules=("fixed",))
    captures = [(80, [("stock", "fixed", "bias")])]
    info = dict(member_order=units,source_roles=[dict(tensor=u,rows=n,cols=2048) for u,n in zip(units,(8192,4096))],format=fmt(512),contract=NVFP4_T2,
                roles=[dict(tensor=units[i],rows=n,role=r) for i,n,r in ((0,2048,"q"),(0,2048,"k"),(0,4096,"v"),(1,4096,"z"))])
    assert dense_source_slices(info) == ((2048,2048,4096),(4096,))
    # v86-optb/stage3-opta/blackwell/prices/schedule.json. These two rank-local
    # censuses include all four wire slices and the single module overhead.
    rows = [dict(operators=[{"module":name, "operator":f"{fmt(q)}/{name}"}],assignment=dict.fromkeys(units,fmt(q)),resident_bytes=[n])
            for q,n in [(512,7178464),(640,8751328)]]
    for row in rows:
        key = row["operators"][0]["operator"]
        captures.append((row["resident_bytes"][0], [(key, name, "weight")]))
    receipt = acquisition_receipt(operators, captures)
    from prismaquant.pact_campaign_io import role_digest
    costs, catalog = {u:{} for u in units}, {}
    for q,ratio in [(512,1.),(640,.25)]:
        catalog[fmt(q)] = {}
        for i,(unit,n,mass) in enumerate(zip(units,(8192,4096),(8.,.01),strict=True)):
            parts = []
            for j in range((3,1)[i]):
                filename = f"wire-{i}-{q}-{j}"
                parts.append(put_wire(tmp_path, filename, filename.encode()))
            catalog[fmt(q)][unit] = parts if i == 0 else parts[0]
            costs[unit][fmt(q)] = dict(b2=mass*ratio,shape=[n,2048],
                                       wire_sha256=role_digest([p["source_wire_sha256"] for p in parts]))
    cap = 7178464 + 64*8192 + 80
    request = dict(platform="sm_121",reference_formats={name:fmt(512)},budgets=[{"resident_bytes":cap}],max_classes=4)
    report = continuous_proposals(request,{f"{fmt(512)}/{name}":info},{name:units},costs,receipt,{"fixed_resident":[80],"blocks":[rows]},
                                  catalog, [], serving_rates={f"{fmt(512)}/{name}":{512,640} if only_anchors else set(range(512,641,16))},
                                  blob_directory=tmp_path)
    if only_anchors:
        conflict = dict(rows[0], assignment=dict.fromkeys(units, candidate_format(fmt(512), scale_group_k=256)))
        with pytest.raises(ValueError, match="R512 resident census differs"):
            continuous_proposals(request, {f"{fmt(512)}/{name}":info}, {name:units}, costs, receipt,
                                 {"fixed_resident":[80], "blocks":[rows+[conflict]]}, catalog, [],
                                 serving_rates={f"{fmt(512)}/{name}":{512,640}}, blob_directory=tmp_path)
        adaptive = continuous_proposals(request | dict(adaptive={}), {f"{fmt(512)}/{name}": info},
            {name: units}, costs, receipt, {"fixed_resident": [80], "blocks": [rows]}, catalog, [],
            serving_rates={f"{fmt(512)}/{name}": {512, 640}}, blob_directory=tmp_path)
        with pytest.raises(ValueError, match="captured fixed resident"):
            continuous_proposals(request | dict(adaptive={}, budgets=[dict(resident_bytes=cap, fixed_bytes=0)]),
                {f"{fmt(512)}/{name}": info}, {name: units}, costs, receipt, {"fixed_resident": [80], "blocks": [rows]},
                catalog, [], serving_rates={f"{fmt(512)}/{name}": {512, 640}}, blob_directory=tmp_path)
        acquired = adaptive["acquisition"]
        assert not acquired["releases"][0]["certified"]  # Mixed siblings still have an optimistic byte bound.
        assert acquired["releases"][0]["incumbent"] == pytest.approx(8.01)
        assert adaptive["proposals"][0]["assignment"] == dict.fromkeys(units, fmt(512))
        assert acquired["estimates"][units[0]][fmt(512)]["interval_type"] == "exact"
        assert any(e["reason"] == "serving" and 576 in e["rates"] for e in acquired["domain_exclusions"])
        mixed = dict(zip(units, (fmt(640), fmt(512))))
        assert mixed in [r["assignment"] for r in acquired["missing_censuses"]]
        operators["mixed"] = replace(op, reference_rungs=(640,512))
        size = cap - 80
        measured = dict(operators=[dict(operator="mixed", module=name)], resident_bytes=[size],
                        assignment=mixed, time_source="measured_whole_tuple")
        result = continuous_proposals(request | dict(adaptive={}), {f"{fmt(512)}/{name}": info}, {name: units},
            costs, acquisition_receipt(operators, captures + [(size, [("mixed", name, "weight")])]),
            {"fixed_resident": [80], "blocks": [rows + [measured]]}, catalog, [],
            serving_rates={f"{fmt(512)}/{name}": {512, 640}}, blob_directory=tmp_path)
        assert result["proposals"][0]["assignment"] == mixed
        assert result["acquisition"]["certified"]
    row, = report["proposals"]
    assert row["resident_bytes"] == cap
    if only_anchors:
        feasible = [(8*(1 if a == 512 else .25) + .01*(1 if b == 512 else .25), a, b)
                    for a,b in product((512,640), repeat=2)
                    if 7178464 + 8192*(a-512) + 4096*(b-512) + 80 <= cap]
        loss, a, b = min(feasible)
        assert (a,b) == (512,640)
        assert row["assignment"] == dict(zip(units,(fmt(a),fmt(b))))
        assert row["b2_fit"] == loss and report["missing_wires"] == []
        return
    assert row["assignment"] == {units[0]:fmt(576),units[1]:fmt(512)}
    assert report["missing_wires"] == [(units[0],FP4,576)]
    assert [row["units"][u]["provenance"] for u in units] == ["interpolated","measured"]


def test_affine_observation_binds_paired_trials_and_refuses_mixed_arms():
    request = dict(family=FP4,activation_contract=NVFP4_T2,module="q",phase="decode")
    op = dict(family=FP4,activation_contract=NVFP4_T2,reference_rungs=[512],structure="dense",
              role_order=["q"],role_rows=[512],columns=256, launches={"decode":["a","b"]})
    trials = [{"A":{"isolated":{"q":1.}},"B":{"isolated":{"q":3.}}}]*8
    cell, anchor = affine_observation(request,op,trials,"uniform",[{"sha256":"1"*64}],2.)
    assert anchor == dict(q256=512,ms=2.,ci95_halfwidth_ms=0.,trials_sha256=["1"*64])
    assert cell["launch"] == ["a","b"] and cell["module"] == "q"
    with pytest.raises(ValueError,match="uniform"):
        affine_observation(request,op|{"reference_rungs":[512,640]},trials,"uniform",[],2.)
    pair = dict(op, role_order=["gate", "up"], role_rows=[256, 256], reference_rungs=[512, 512])
    with pytest.raises(ValueError, match="uniform"):
        affine_observation(request, dict(pair, reference_scale_group_k=[256, 16]), trials, "uniform", [], 2.)
    assert affine_observation(request, dict(op, reference_scale_group_k=[16]), trials, "uniform", [], 2.)[0] == cell
    for fields in (dict(reference_scale_group_k=[256]), dict(default_scale_group_k=256)):
        assert affine_observation(request, op | fields, trials, "uniform", [], 2.)[0] == dict(cell, scale_group_k=256)


def test_measurement_intake_refuses_repinned_screens(tmp_path):
    from types import SimpleNamespace
    from prismaquant.pact_campaign_prices import cost_table
    from prismaquant.pact_campaign_io import write
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec

    ref = SimpleNamespace(sha256="a"*64)
    receipt = SimpleNamespace(scope=SimpleNamespace(checkpoint_sha256=ref.sha256, routing_trace_sha256=None,
                                                    profile_sha256=ref.sha256), evidence={"fit_ids":ref})
    doc = dict(plan_inputs_sha256=ref.sha256, weights_sha256=ref.sha256, routing_traces_sha256=None,
               fit_ids_sha256=ref.sha256, total_seqs=256, seq_len=512, k_probes=16, seed_base=7000,
               token_scope="all", gate_estimator="swiglu_finite_delta_v1", probe_distribution="rademacher", temperature=1., components=["W","A","WA"])
    fmt = BF+"_R1024"
    def read(overrides, cell):
        data = doc | dict(per_unit={"lm_head":{fmt:dict(shape=[248320,2048],wire_sha256="b"*64,b2=.125) | cell}}) | overrides
        return cost_table({"sensitivity":[write(tmp_path,codec.sha256(data)+".json",codec.encoded(data))]},tmp_path,receipt)
    assert read({}, {})["lm_head"][fmt]["b2"] == .125
    for record, cell in [({"components":["weight_mse"]}, {}), ({},{"cost_source":"interpolated"}),
                         ({},{"currency":"weight_mse"})]:
        with pytest.raises(ValueError,match="B2"):
            read(record,cell)


def test_surface_to_solver_keeps_currency_wire_and_measurement_origin():
    from prismaquant.tessera_rate_surface import TesseraRateSurface, densify_rate_surface, rate_surface_solver_menu
    from prismaquant.tessera_full_domain_acquisition import adaptive_acquisition_from_records

    def records(unit, currency, losses=(4.,1.)):
        surface = TesseraRateSurface(unit, FP8,"tight",currency,(256,512),losses,(.2,.1))
        return densify_rate_surface(surface,(256,256),q256_values=[256,384,512],measured_wires={256:"a"*64,512:"b"*64})
    rows = records("p","b2")
    candidates = rate_surface_solver_menu({"p":rows},currencies={"p":"b2"})["p"]
    registry = {(c.quality_origin,c.wire_sha256):c for c in candidates}
    assert registry["measured","a"*64].predicted_dloss_stderr == .2
    assert registry["interpolated",None].cost_currency == "b2"
    with pytest.raises(ValueError,match="currency"):
        rate_surface_solver_menu({"p":rows,"v":records("v","weight_mse")},currencies={"p":"b2","v":"b2"})
    from prismaquant.tessera_allocator import tessera_pareto_frontier, tessera_rate_distortion_hull
    screen = records("p","weight_mse",(.125,.0625))[0]
    measured = rows[-1]
    assert screen.memory_bytes < measured.memory_bytes and screen.predicted_dloss_mean < measured.predicted_dloss_mean
    for prune in (tessera_pareto_frontier,tessera_rate_distortion_hull):
        with pytest.raises(ValueError,match="currenc"):
            prune([screen,measured])
    result = adaptive_acquisition_from_records(FP8,rows,max_new_points=1)
    assert result["measured_q256"] == [256,512]
    assert result["measured_record_identities"] == sorted([rows[0].identity_sha256,rows[2].identity_sha256])


def test_price_trace_pair_binds_catalog_and_measurements_to_receipt():
    from types import SimpleNamespace
    from prismaquant.pact_campaign_prices import require_price_traces

    record = {"fit_trace_sha256": "1"*64, "gate_trace_sha256": "2"*64}
    receipt = SimpleNamespace(evidence={k.removesuffix("_sha256"):SimpleNamespace(sha256=v) for k,v in record.items()})
    require_price_traces(record, receipt)
    require_price_traces({"fit_trace":{"sha256":"1"*64}, "gate_trace":{"sha256":"2"*64}}, receipt)
    for bad in ({}, {"fit_trace_sha256":"1"*64}, record | {"gate_trace_sha256":"3"*64},
                record | {"fit_trace":{"sha256":"0"*64}}):
        with pytest.raises(ValueError, match="trace"):
            require_price_traces(bad, receipt)
    with pytest.raises(ValueError, match="trace"):
        require_price_traces(record, SimpleNamespace(evidence={}))
    require_price_traces({}, SimpleNamespace(evidence={}))


def test_direct_joint_observation_survives_cancellation_and_free_upgrade():
    from prismaquant import tessera_rate_surface as rs

    surface = rs.second_moment_surface_from_probes("u",FP8,"tight","b2",resolve_activation_contract(FP8),
        (1e8,1e8),{512:(-1e8-1,)*2,768:(-1e8+1,)*2})
    assert surface.anchor_dloss == (.5,.5)
    assert surface.predict(512) == .5 and surface.predict_components(768)["predicted_dloss"] == .5
    assert rs._greedy_allocate({"u":{512:4.,768:1.}},{"u":{512:100,768:100}},100) == {"u":768}


def test_discrete_budget_replays_the_ungrouped_oracle():
    # Greedy gain/byte picks A and strands one byte. B and C can use all four.
    menus = {u:[Choice({u:"low"},loss,1),Choice({u:"high"},0.,1+step)]
             for u,loss,step in [("a",5.,3),("b",3.,2),("c",3.,2)]}
    for cap in range(3,11):
        pick = water_fill(menus,cap)
        feasible = (p for p in product(*menus.values()) if sum(c.resident_bytes for c in p) <= cap)
        assert sum(c.b2 for c in pick.values()) == min(sum(c.b2 for c in p) for p in feasible)


def test_native_rank_and_role_grids_follow_the_kernel():
    from dataclasses import replace
    from tessera.metadata import REGDIRECT_LIBRARY

    st = RoutedStorage(FP4,NVFP4_T2,"sm_121",None,512,512,(("a"*64,)*3,))
    assert st.legal_rates("gate_proj")[0] == 128
    assert st.legal_rates("down_proj") == tuple(range(128,1025,16))
    t1 = replace(st,activation_contract=resolve_activation_contract(FP4),tp_size=2)
    assert 1024 in t1.legal_rates("down_proj")
    assert not replace(t1,tp_size=4).legal_rates("down_proj")
    fp8 = replace(st,family=FP8,activation_contract=FP8_T2,library=REGDIRECT_LIBRARY)
    assert fp8.legal_rates("down_proj") == (512,768,1024,1280)
    general = replace(fp8,activation_contract=resolve_activation_contract(FP8),library="e4m3")
    assert general.legal_rates("gate_proj") == tuple(range(256,2049,16))
    bf = replace(general,family=BF,activation_contract=resolve_activation_contract(BF),library="value")
    assert bf.legal_rates("gate_proj") == tuple(range(256,2049,16))
    assert replace(bf,tp_size=4).legal_rates("down_proj") == tuple(range(256,2049,256))
    assert not replace(bf,tp_size=8).legal_rates("down_proj")


@pytest.mark.parametrize("projection", ["gate_proj", "up_proj", "down_proj"])
def test_fp8_mma_routed_rates_cover_the_full_window_domain(projection):
    shape = (2048, 512, 1, 0, projection)
    assert (_routed_rates(FP8, "fp8_per_token_dynamic", "sm_121", "e4m3mma", *shape)
            == _routed_rates(BF, "bf16_unquantized", "sm_121", "value", *shape)
            == tuple(range(256, 2049, 16)))


def test_missing_role_wires_keep_frame_pending_and_real_parts_count_once(tmp_path):
    from hashlib import sha256
    from prismaquant.pact_continuous_campaign import price_target_frames
    from tessera.fused_frame import frame_bytes

    units = ["in_proj_b", "in_proj_a"]
    roles = ["in_proj_b", "in_proj_a"]
    template = {"unit":{"member_order":units,"roles":[dict(tensor=u,role=r) for u,r in zip(units,roles)]}}
    fmt = BF+"_R1024"
    assignment = dict.fromkeys(units,fmt)
    catalog = {fmt:{}}
    for u, n in zip(units,(65111,67559)):
        assert price_target_frames(template,assignment,catalog,tmp_path) == {"unit":None}
        data = bytes(n)
        (tmp_path/u).write_bytes(data)
        digest = sha256(data).hexdigest()
        catalog[fmt][u] = dict(rel_path=u, source_wire_sha256=digest,blob_sha256=digest,blob_bytes=n)
    expected = 132670 + frame_bytes(roles)
    assert price_target_frames(template,assignment,catalog,tmp_path)["unit"] == expected
    # Two activation operators share the same physical wire on different source owners.
    fp8 = FP8 + "_R1024"
    t2 = fp8 + "@" + FP8_T2
    aliases = {fp8:{units[0]:catalog[fmt][units[0]]}, t2:{units[1]:catalog[fmt][units[1]]}}
    assignments = dict.fromkeys(units, fp8)
    assert not plan_ondemand_wire_targets([assignments], aliases, directory=tmp_path)
    assert price_target_frames(template, assignments, aliases, tmp_path)["unit"] == expected
    (tmp_path/units[0]).unlink()
    (tmp_path/units[1]).unlink()
    assert price_target_frames(template,assignments,aliases,tmp_path)["unit"] is None
    assert plan_ondemand_wire_targets([assignments,dict.fromkeys(units,t2)], aliases, directory=tmp_path) == [
        (u,FP8,1024) for u in sorted(units)]
    (tmp_path/units[1]).write_bytes(bytes(67558)+b"x")
    with pytest.raises(ValueError,match="size or digest"):
        price_target_frames(template,assignments,aliases,tmp_path)
    (tmp_path/units[1]).write_bytes(bytes(67559))
    aliases[t2][units[0]] = aliases[t2][units[1]]
    with pytest.raises(ValueError, match="different weight wires"):
        plan_ondemand_wire_targets([assignments], aliases, directory=tmp_path)


def test_ordered_legacy_and_shared_wire_receipts(tmp_path):
    from prismaquant.pact_campaign_io import catalog_record
    from prismaquant.pact_continuous_surface import WireCatalog
    from prismaquant.pact_wire_catalog import Wave2CRecords, role_digest

    fmt = FP4 + "_R896"
    alias = fmt + "@" + NVFP4_T2
    roles = [dict(file=f"{i}", blob_bytes=5, blob_sha256="a"*64, source_wire_sha256="a"*64,
                  identity=dict(unit="q", source="w", recipe={}, calibration="h", encoder_source_sha256="e"*64,
                                dense_slice=dict(row_offset=i, source_rows=1, padding_rows=0, tensor="q"),
                                input_global_scale=2.5)) for i in (0, 1)]
    legacy = {fmt: {"q": roles}}
    with pytest.raises(KeyError):
        catalog_record(legacy, alias, "q")
    with pytest.raises(KeyError):
        WireCatalog(legacy, tmp_path).require_observed_identity("q", alias, role_digest(["a"*64]*2))
    original = ["b"*64, "c"*64]
    reframed = Wave2CRecords(dict(schema="pact.lfm2_moe.wave2c.shared_export_cache.v1",
            catalog={fmt: {"q": [row | dict(source_wire_sha256=d) for row, d in zip(roles, original, strict=True)]}}))
    observed = WireCatalog(reframed, tmp_path)
    observed.require_observed_identity("q", alias, role_digest(original))
    with pytest.raises(ValueError, match="B2 wire differs"):
        observed.require_observed_identity("q", alias, role_digest(original[::-1]))
    catalog = legacy | {alias: {"q": deepcopy(roles)}}
    other = catalog[alias]["q"]
    for i, row in enumerate(other):
        row["file"] = f"old-alias-{i}"
        del row["identity"]["input_global_scale"]
    assert catalog_record(catalog, alias, "q") is other
    with pytest.raises(KeyError):
        catalog_record(legacy | {alias: {}}, alias, "q")
    for patch in (dict(blob_bytes=True), dict(blob_bytes=6), dict(blob_sha256="b"*64),
                  dict(source_wire_sha256="b"*64), dict(weight_wire_key="c"*64)):
        with pytest.raises(ValueError):
            catalog_record(legacy | {alias: {"q": [other[0] | patch, other[1]]}}, fmt, "q")
    for key in ("unit", "source", "calibration", "recipe", "encoder_source_sha256", "dense_slice"):
        with pytest.raises(ValueError, match="different weight wires"):
            catalog_record(legacy | {alias: {"q": [other[0] | dict(identity=other[0]["identity"] | {key: "wrong"}),
                                                    other[1]]}}, fmt, "q")
    for wrong in (other[:1], other[::-1]):
        with pytest.raises(ValueError):
            catalog_record(legacy | {alias: {"q": wrong}}, alias, "q")


def test_affine_requires_observed_single_l3_physical_cores(tmp_path):
    from prismaquant.pact_cpu_placement import placement_evidence, require_single_l3

    for cpu in range(5):
        tree = tmp_path/f"cpu{cpu}"
        cache = tree/"cache/index3"
        cache.mkdir(parents=True)
        (cache/"level").write_text("3")
        (cache/"shared_cpu_list").write_text("0-4")
        (tree/"topology").mkdir()
        (tree/"topology/thread_siblings_list").write_text(str(cpu))
    masks = {tuple(range(5))}
    require_single_l3(placement_evidence(masks,tmp_path))
    (tmp_path/"cpu4/cache/index3/shared_cpu_list").write_text("4-8")
    with pytest.raises(ValueError,match="one L3"):
        require_single_l3(placement_evidence(masks,tmp_path))
    with pytest.raises(ValueError,match="one observed"):
        require_single_l3([])


def test_captured_fp8_grid_uses_its_own_operator_image_and_launch():
    from types import SimpleNamespace
    from prismaquant.pact_continuous_campaign import captured_rates

    table = installed_runtime_snapshot().eligibility
    families = [c for c in table.cells if c.family == FP8 and c.platform == "sm_121"
                and c.structure == "routed_moe" and c.regime == "decode"]
    def grid(cell, operator, launch=None):
        scope = SimpleNamespace(tessera_serve_mode="resident", execution_mode="eager",
                                serving_source_sha256=cell.runtime_serving_source_sha256 or None)
        op = SimpleNamespace(family=FP8, structure="routed_moe", activation_contract=operator,
                             launches={"decode":launch or cell.executes[0]})
        return captured_rates(table,scope,op,"sm_121",cell.runtime_image,{"decode":1})

    t2 = next(c for c in families if c.activation_contract == FP8_T2)
    t1 = next(c for c in families if c.runtime_image == t2.runtime_image and c.activation_contract != FP8_T2)
    assert grid(t2,FP8_T2) == {512,768,1024,1280}
    # The T1 control on this exact Qwen image has a repetitive smoke receipt.
    assert not grid(t1,t1.activation_contract)
    legacy = next(c for c in families if c.id == "tessera_e4m3_k1_routed_moe_sm121_decode_resident")
    covered = set.union(*(grid(legacy,t1.activation_contract,pair) for pair in legacy.executes))
    assert covered == set(range(768,1265,16))
    assert not grid(t2,t1.activation_contract) and not grid(t1,FP8_T2)


@pytest.mark.parametrize("family", [BF, FP4])
def test_affine_receipt_replays_paired_draws_and_publishes_only_qualified_rungs(family):
    from types import SimpleNamespace
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec

    placements = [dict(cpus=list(range(5)),core_siblings=[[i] for i in range(5)],l3_shared=[list(range(5))]*5)]
    artifacts, refs, times, anchors = {}, {}, {}, {}
    request = dict(family=family, activation_contract=resolve_activation_contract(family), module="q", phase="decode")
    def measure(q, ms, k=None):
        arm = str(q) if k is None else f"{q}_S{k}"
        op = dict(**{k:request[k] for k in ("family","activation_contract")}, modules=["q"],structure="dense",
                  role_order=["q"],role_rows=[256],columns=512,reference_rungs=[q],launches={"decode":["x","y"]})
        if k:
            op["reference_scale_group_k"] = [k]
        census = dict(arm=arm,rank=0,isolated_cpu_placement=placements,placement={"layout":"uniform"},operators={arm:op})
        sample = {"isolated":{"q":ms}}
        trials = dict(census_sha256=codec.sha256(census), rows=[dict(phase="decode",rep=i,A=sample,B=sample) for i in range(8)])
        for key, artifact in (("census/"+arm,census),("trials/"+arm,trials)):
            artifacts[key] = artifact
            refs[key] = SimpleNamespace(sha256=codec.sha256(artifact))
        times[arm] = {"decode":{"q":ms}}
        return affine_observation(request,op,trials["rows"],"uniform",[{"sha256":codec.sha256(trials)}],ms)
    for q in (512,768,1024):
        cell, anchors[str(q)] = measure(q, q/256)
    if family == FP4:
        measure(768, 9., 256)
    cell["scope_sha256"] = "d"*64
    receipt = SimpleNamespace(evidence=refs,scope_digest=cell["scope_sha256"],scope=SimpleNamespace(tensor_parallel=1))
    records = [dict(cell=cell,anchors=anchors,tolerance=dict(abs_tol_ms=0.,rel_tol=0.,ci_scale=1.))]
    def replay():
        return replay_affine_prices(records,receipt,artifacts.__getitem__,times,{codec.sha256(cell):{512,640,768,1024}})
    result, = replay()
    assert [(r["q256"],r["latency_ms"]) for r in result["prices"]] == [(512,2.),(640,2.5),(768,3.),(1024,4.)]
    assert result["prices"][1]["latency_source"] == "affine_verified"
    artifacts["census/768"]["isolated_cpu_placement"] = []
    with pytest.raises(ValueError,match="one observed"):
        replay()
    artifacts["census/768"]["isolated_cpu_placement"] = placements
    anchors["768"]["ms"] += .01
    with pytest.raises(ValueError,match="sealed"):
        replay()
    anchors["768"]["ms"] -= .01
    _, contradictory = measure(896, 3.534)
    with pytest.raises(ValueError,match="896 omitted"):
        replay()
    anchors["896"] = contradictory
    with pytest.raises(ValueError,match="R896 held-out"):
        replay()


def test_affine_price_binds_decoder_geometry_and_scope():
    from types import SimpleNamespace
    from prismaquant.pact_continuous_campaign import _latency_prices
    from prismaquant.pact_stage2_affine import affine_cell

    fields = dict(family=FP8, activation_contract=FP8_T2, structure="routed_moe", columns=512,
                  role_order=["gate","up","down"],role_rows=[256,256,512],launches={"decode":["x","decoder_a"]})
    op = SimpleNamespace(**fields)
    cell = dict(affine_cell("m","decode",**fields), scope_sha256="f"*64)
    row = {"cell":cell, "prices":[{"q256":768,"latency_ms":1.5}]}
    other = [dict(row,cell=cell|v,prices=[{"q256":768,"latency_ms":9.}]) for v in
             ({"launch":["x","decoder_b"]},{"columns":1024},{"role_order":["up","gate","down"]},{"scope_sha256":"b"*64})]
    assert _latency_prices(other+[row],"m","decode",op,"f"*64)[768]["latency_ms"] == 1.5
    assert not _latency_prices(other,"m","decode",op,"f"*64)
    with pytest.raises(ValueError, match="ambiguous"):
        _latency_prices([row,row],"m","decode",op,"f"*64)
    op.family, op.activation_contract = FP4, NVFP4_T2
    cell = dict(cell, family=FP4, activation_contract=NVFP4_T2)
    prices = [dict(row, cell=cell), dict(cell=dict(cell, scale_group_k=256), prices=[{"q256":768,"latency_ms":9.}])]
    for k, ms in ((16, 1.5), (256, 9.)):
        op.reference_scale_group_k = (k,)*3
        assert _latency_prices(prices, "m", "decode", op, "f"*64)[768]["latency_ms"] == ms


def test_class_local_envelopes_retain_private_rungs():
    from dataclasses import replace

    curves = {}
    for e, (lo, hi, mass) in enumerate(((512,768,.01),(768,1024,100.))):
        for proj in ("gate_proj","up_proj","down_proj"):
            name = f"mlp.experts.{e}.{proj}"
            c = curve(name,{lo:mass,hi:mass/2},structure="routed_moe")
            curves[name] = replace(c, rates=(lo,hi))
    storage = RoutedStorage(BF,resolve_activation_contract(BF),"sm_121","value",512,512,(("a"*64,)*3,)*2)
    price = 0.0001
    def objective(pairs):
        size, _ = storage.parts(pairs)
        loss = sum((.01,100.)[e] * sum(1 if q == (512,768)[e] else .5 for q in (a,a,b))
                   for e,(a,b) in enumerate(pairs))
        return loss + price*size
    candidates = product(product((512,768),repeat=2),product((768,1024),repeat=2))
    best = min(candidates, key=objective)
    assert best == ((512,512),(1024,1024))
    choice = partition_experts(curves,storage,max_classes=2,byte_price=price).choice
    assert choice.b2 + price*choice.resident_bytes == pytest.approx(objective(best))
    assert list(choice.assignments.values()) == [BF+"_R512"]*3+[BF+"_R1024"]*3


def test_public_menu_preserves_pinned_routed_t2_operator():
    from prismaquant.lane_eligibility import ServingContext
    from prismaquant.tessera_menu import expand_tessera_menu

    cell = next(c for c in installed_runtime_snapshot().eligibility.cells if c.family == FP8 and
                c.platform == "sm_121" and c.structure == "routed_moe" and c.activation_contract == FP8_T2)
    ctx = ServingContext(platform=cell.platform,structure=cell.structure,residency="resident",
                         runtime_image=cell.runtime_image,execution_mode="eager",activation_contract=FP8_T2)
    menu = expand_tessera_menu((512,512),step_q256=16,serving_context=ctx)
    assert {row.format_name for row in menu} == {f"{FP8}_R{q}@{FP8_T2}" for q in (512,768,1024,1280)}


def window_encoding(q, code):
    import torch
    from tessera.encode import EncodedUnit
    from tessera.manifest import BodyKind, ScalePlaneKind

    zero = torch.zeros((512,512),dtype=torch.uint8)
    empty = torch.empty(0,dtype=torch.uint8)
    return EncodedUnit(rates=(q//256,)*512, anchors=zero, codes=zero, body_bits=zero, completion_bits=zero,
                       scale_base=empty,scale_refine=empty,release_index=empty.long(),release_code=empty.long(),
                       sse=0.,body=BodyKind.WINDOW,window_bits=14,window_codes=torch.full((1<<14,),code),
                       scale_plane=ScalePlaneKind.CHANNEL,scale_rows=torch.ones(512,dtype=torch.float16),completion_limit=0)


@pytest.mark.parametrize("library, table_entry_bytes", [("e4m3", 2), ("e4m3mma", 1)])
def test_routed_winner_reprices_distinct_tables_and_requests_absent_wire(tmp_path, library, table_entry_bytes):
    from dataclasses import replace
    from types import SimpleNamespace
    from tessera.alphabet import E4M3_GRID
    from tessera.unit_artifact import build_unit_artifact
    from prismaquant.commingling_receipt import OperatorScope
    from prismaquant.pact_continuous_campaign import continuous_proposals

    module = "mlp.experts"
    units = tuple(f"{module}.0.{p}_proj" for p in ("gate","up","down"))
    fmt = lambda q: f"{FP8}_R{q}"
    act = resolve_activation_contract(FP8)
    low, high = 768, 1024
    op = OperatorScope(0,(module,),FP8,"routed_moe",act,units,(512,)*3,512,(low,)*3,module,{},act)
    key = f"{fmt(low)}/{module}"
    receipt = SimpleNamespace(scope_digest="a"*64,scope=SimpleNamespace(tensor_parallel=1,operators={key:op}))
    roles = [dict(tensor=u,rows=512,cols=512,role=p) for u,p in zip(units,("w1","w3","w2"))]
    template = dict(member_order=units,source_roles=roles,roles=roles,format=fmt(low),contract=act,experts=1,
                    native_library=library,hidden_size=512,intermediate_size=512)
    costs = {u:{} for u in units}
    catalog = {}
    for q,code in ((low,32),(high,40)):
        encoded = window_encoding(q, code)
        catalog[fmt(q)] = {}
        for u in units:
            blob = build_unit_artifact(encoded,u,E4M3_GRID,q,fixture_id=None)[2]
            record = put_wire(tmp_path, f"{q}-{u}", blob)
            catalog[fmt(q)][u] = record
            costs[u][fmt(q)] = dict(shape=[512,512],wire_sha256=record["blob_sha256"],
                                    b2=(100. if u == units[2] else 1.) if q == low else .25)
    storage = RoutedStorage(FP8,act,"sm_121",library,512,512,(("a"*64,)*3,))
    base = storage.parts([(low,low)])[0]
    shared = storage.parts([(low,high)])[0]
    exact = shared + table_entry_bytes*(1 << 14)
    block = [dict(operators=[dict(module=module)],assignment=dict.fromkeys(units,fmt(low)),resident_bytes=[base])]
    request = dict(platform="sm_121",reference_formats={module:fmt(low)},max_classes=1,
                   budgets=[dict(resident_bytes=b) for b in (shared,exact)])
    def propose():
        return continuous_proposals(request,{key:template},{module:units},costs,receipt,
                                    dict(fixed_resident=[0],blocks=[block]),catalog,[],
                                    serving_rates={key:{low,high}},blob_directory=tmp_path)
    report = propose()
    fallback, mixed = report["proposals"]
    assert fallback["resident_cap_verified"] and fallback["resident_bytes"] == base
    assert fallback["assignment"] == dict.fromkeys(units,fmt(low))
    assert mixed["resident_cap_verified"] and mixed["resident_bytes"] == exact
    assert mixed["assignment"] == dict(zip(units,(fmt(low),fmt(low),fmt(high)))) and not report["missing_wires"]
    operators = {key:op, "hi":replace(op, reference_rungs=(high,)*3), "mixed":replace(op, reference_rungs=(low,low,high))}
    high_bytes = storage.parts([(high,high)])[0]
    captured = acquisition_receipt(operators, [(base, [(key,module,"stack")]), (high_bytes, [("hi",module,"stack")]),
                                               (exact, [("mixed",module,"stack")])])
    captured = replace(captured, measured_tuples={("decode", (("mixed",module),)):7})
    rows = [block[0] | dict(operators=[dict(operator=key,module=module)]),
            dict(operators=[dict(operator="hi",module=module)], assignment=dict.fromkeys(units,fmt(high)), resident_bytes=[high_bytes]),
            dict(operators=[dict(operator="mixed",module=module)], assignment=mixed["assignment"],
                 resident_bytes=[exact], time_source="measured_whole_tuple", phase_ms={"decode":"7"})]
    def adaptive():
        return continuous_proposals(request | dict(adaptive={}), {key:template}, {module:units}, costs, captured,
                                    dict(fixed_resident=[0],blocks=[rows]), catalog, [],
                                    serving_rates={key:{low,high}},blob_directory=tmp_path)["acquisition"]
    measured = adaptive()
    tight, fit = measured["releases"]
    assert tight["assignment"] == fallback["assignment"] and fit["assignment"] == mixed["assignment"]
    assert fit["resident_bytes"] == exact and fit["incumbent"] == 2.25
    assert measured["certified"] and not measured["missing_censuses"]
    rows[-1]["phase_ms"]["decode"] = "6"
    with pytest.raises(ValueError, match="measured tuple"):
        adaptive()
    (tmp_path / catalog[fmt(high)][units[2]]["rel_path"]).unlink()
    pending = propose()
    for row in pending["proposals"]:
        assert row["resident_cap_verified"] is False and row["resident_bytes"] is None
        assert row["pending_resident_modules"] == [module] and row["projected_resident_bytes"] == shared
    assert pending["missing_wires"] == [(units[2],FP8,high)]


@pytest.mark.parametrize("gate_truth,expected", [(1., 1.), (8., 4.)])
def test_layer_held_out_decision_selects_correction(gate_truth, expected):
    from prismaquant.pact_continuous_surface import FitScope, Pilot, PilotCalibration

    scope = FitScope(BF, resolve_activation_contract(BF), "dense", "down", "draw", "window")
    c = curve("unit", {512: 8., 768: 2.})
    rows = []
    for split, layers in (("fit", (0, 1)), ("gate", (2, 3)), ("calibrate", (4, 5))):
        for layer in layers:
            rows.append(Pilot(layer, split, scope, c, 640, gate_truth if split == "gate" else 1., 1, "block", "mid"))
            rows.append(Pilot(layer, split, scope, c, 768, 2., 1, "block", "anchor"))
    model = PilotCalibration(rows, min_samples=2)
    estimate = model.estimate(c, 640, scope, 6)
    assert (estimate.interval_type, estimate.evidence_count) == ("log", 2)
    assert estimate.center == pytest.approx(expected)
    assert estimate.lower <= 1. <= estimate.upper
    if expected == 4.:
        assert estimate.center == c.prediction(640)
    assert model.estimate(c, 640, scope, 4).interval_type == "uncalibrated"
    for q in (528, 784):
        est = model.estimate(c, q, scope, 6)
        assert (est.calibrated, est.lower, est.upper, est.extrapolation) == (False, 0., float("inf"), q == 784)
    zero = curve("unit", {512: 0., 768: 0.})
    rows = [Pilot(layer, "calibrate", scope, zero, 640, 3., 1, "block", "mid", repeat_sd=1.) for layer in (0, 1)]
    additive = PilotCalibration(rows, min_samples=2).estimate(zero, 640, scope, 2)
    assert additive.interval_type == "additive" and additive.upper == pytest.approx(4.)
    reverse = curve("unit", {512: 3., 640: 0., 768: 2.})
    for q, raw in reverse.anchors:
        exact = model.estimate(reverse, q, scope, 6)
        assert (exact.center, exact.lower, exact.upper, exact.interval_type) == (raw, raw, raw, "exact")


def test_fallback_routes_use_the_capture_for_ranking_and_intervals(tmp_path):
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    from prismaquant.pact_campaign_io import write
    from prismaquant.pact_frontier_acquisition import propose

    def put(name, doc):
        return write(tmp_path, name, codec.encoded(doc))
    low, mid, high = formats = [f"{BF}_R{q}" for q in (512, 640, 768)]
    counts = dict(hot=2, cold=0, active=2, first=2, second=2)
    legal = {u: dict(layer=i, structure="routed_moe", choices=[dict(assignment={u: f}) for f in formats])
             for i, u in enumerate(counts)}
    observations = {n: {f: dict(b2=1., shape=[1, 1]) for f in formats} for n in counts}
    for n in ("hot", "cold", "active"):
        del observations[n][mid]
    pilot = dict(recipes=dict.fromkeys(formats, "window"), policy=dict(min_samples=2), alternatives=[
        dict(unit=n, format=mid, anchors=[low, high], split="calibrate", resident_bytes=1, decision=n, option=mid)
        for n in ("first", "second")])
    calibration = dict(fit_ids_file_sha256="a"*64, moe_hessian_mode="routing_weighted_gate_up", moe_hessian_eps=.01)
    plan = dict(expert_units={n: dict(tensor=n+".weight", expert=0) for n in counts})
    provenance = dict(unrouted_fallback_units=["cold"], zero_grad_fallback_units=["hot"])
    inputs = dict(fit_ids=dict(sha256="a"*64), moe_hessian_eps=.01, hout_diags=dict(sha256="b"*64))
    def bind(**changes):
        identity = dict(units=dict.fromkeys(counts, [1, 1]), calibration=calibration,
                        hout_diag_sha256="b"*64, hout_diag_provenance=provenance,
                        moe_hessian_layers={n: dict(routed_tokens=[c]) for n, c in counts.items()})
        capture = put("capture-" + codec.sha256(changes), dict(identity=identity | changes))
        inputs["hessian_reference"] = put("ref-" + capture["sha256"], dict(canonical_capture=capture,
            counts=dict.fromkeys(counts, 4), provenance=dict(calibration, hessian_role="fit")))
        return capture["sha256"]
    digest = bind()
    coverage = {n: dict(route_count=count, fallback_diagonal=True, capture_identity=digest,
                        normalization="per_token", route_weight_included=False, route_second_moment=.25,
                        output_fisher_mass=1.) for n, count in (("cold", 0), ("hot", 2))}
    budgets, wires = [dict(resident_bytes=10)], set(product(counts, formats))
    def acquire(rows):
        return propose(observations, legal, budgets, wires, features=rows, scope="draw", pilot=pilot,
                       fit_capture=(plan, inputs, tmp_path))
    initial = acquire(coverage)
    assert initial["features"] == coverage
    assert {b["layer_bundle"]: b["expected_benefit"] for b in initial["next_batches"]} == {0: .625, 1: 0., 2: 2.5}
    estimates = acquire({})["estimates"]
    assert estimates["active"][mid]["interval_type"] == "log"
    for n in ("hot", "cold"):
        assert estimates[n][mid]["interval_type"] == "uncalibrated" and estimates[n][mid]["upper"] is None
        assert estimates[n][low]["interval_type"] == "exact"
    for change in (dict(route_count=0), dict(route_count=True), dict(capture_identity="wrong"), dict(normalization="sum"),
                   dict(route_weight_included=True), dict(fallback_diagonal=False), dict(route_weight_included=0)):
        with pytest.raises(ValueError, match="fit capture"):
            acquire(coverage | {"hot": coverage["hot"] | change})
    with pytest.raises(ValueError, match="pinned fit capture"):
        propose(observations, legal, budgets, wires, features=coverage, scope="draw")
    for claim in (dict(route_weight_included=False), dict(normalization="sum"), dict(zero_grad_fallback_units=["cold"])):
        bind(hout_diag_provenance=provenance | claim)
        with pytest.raises(ValueError, match="Fisher normalization or fallback"):
            acquire({})
    bind(moe_hessian_layers={})
    with pytest.raises(ValueError, match="routed Hessian receipt"):
        acquire({})


def test_multi_cap_refinement_replays_measured_optima_and_forced_bounds():
    from prismaquant.pact_continuous_campaign import propose
    from prismaquant.pact_frontier_acquisition import snap_anchors

    assert snap_anchors([256, 288, 320], [272, 320]) == [256, 320]
    assert snap_anchors([256, 288, 320], [256, 256]) == [256, 288, 320]
    assert snap_anchors([256], []) == [256]
    fmts = [f"{BF}_R{q}" for q in (256, 768, 1024, 2048)]
    truth = {"hot": (10., 8., 4., .01), "cold": (5., 4., 2., .02)}
    legal = {u: dict(layer=i, structure="head", choices=[
        dict(assignment={u: f}, resident_bytes=size) for f, size in zip(fmts, (1, 2, 3, 4))])
        for i, u in enumerate(truth)}
    budgets = [dict(resident_bytes=n) for n in (4, 5, 8)]
    wires, observations = set(), {n: {} for n in truth}
    initial = propose(observations, legal, budgets, wires)
    assert all(r["incumbent"] is None and r["lower"] == 0 for r in initial["releases"])
    assert initial["next_batches"][0]["seed"]
    results = []
    for _ in range(9):
        doc = propose(observations, legal, budgets, wires)
        results.append(doc)
        if doc["certified"]:
            break
        batch = doc["next_batches"][0]
        for n, f in batch["missing_evals"]:
            assert f not in observations[n]
            observations[n][f] = {"b2": truth[n][fmts.index(f)]}
        wires.update(batch["missing_wires"])
    for cap, r in zip((4, 5, 8), results[-1]["releases"]):
        oracle = min(truth["hot"][i]+truth["cold"][j] for i, j in product(range(4), repeat=2) if i+j+2 <= cap)
        assert r["certified"] and r["lower"] <= oracle <= r["incumbent"]
        assert r["incumbent"]-r["lower"] < .005*r["lower"]
        assert r["incumbent"] == pytest.approx(oracle)
    assert results[-1]["releases"][-1]["assignment"]["cold"] == fmts[-1]
    for doc in results:
        for proof in doc["forced_exclusions"]:
            assert len(proof["releases"]) == len(budgets)
            assert all(p["resident_lower_bytes"] > p["variable_cap"] if p["reason"] == "resource" else
                       p["lower"] > p["incumbent"] for p in proof["releases"])


def test_acquisition_counts_aliases_and_consumes_only_sound_partial_bounds():
    from prismaquant.pact_continuous_campaign import propose

    known, wire = f"{BF}_R512", f"{FP8}_R512"
    alias = candidate_format(wire, FP8_T2)
    block = {"b": dict(layer=0, choices=[dict(assignment={"unit": f}, resident_bytes=1) for f in (known, wire, alias)])}
    observations = {"unit": {known: {"b2": 4.}}}
    inventory = {("unit", known)}
    def plan():
        return propose(observations, block, [dict(resident_bytes=1)], inventory,
                       load_seconds=1., encode_seconds=2., score_seconds=3.)
    batch, = plan()["next_batches"]
    assert batch["normalized_gain"] == 1.
    assert batch["marginal_seconds"] == 9. and batch["missing_wires"] == [("unit", wire)]
    assert batch["missing_evals"] == [("unit", wire), ("unit", alias)]
    timings = dict(teacher_seconds=5, dense={wire: dict(encode_seconds=2, score_seconds=3), alias: dict(score_seconds=4)})
    def measured():
        return propose(observations, block, [dict(resident_bytes=1)], inventory, timings=timings)["next_batches"][0]
    assert measured()["marginal_seconds"] == 15
    inventory.add(("unit", wire))
    assert plan()["next_batches"][0]["marginal_seconds"] == 7.
    assert measured()["marginal_seconds"] == 13
    partial = dict(status="early_stopped_lower_bound", cost_source="early_stopped_lower_bound",
                   b2_lower_bound=5., completed_windows=1, total_windows=2)
    observations["unit"].update({wire: partial, alias: partial})
    result = plan()
    assert result["certified"] and result["releases"][0]["dual_lower"] == 4.
    assert {row["assignment"]["unit"] for row in result["forced_exclusions"]} == {wire, alias}


def test_frontier_acquisition_on_archived_blackwell_caps():
    import gzip
    import json
    import re
    from pathlib import Path
    from prismaquant.activation_operators import weight_format
    from prismaquant.pact_continuous_campaign import propose

    # Uniform block B2 and TP1 bytes from the v86-optb Blackwell Stage 3 schedule.
    artifact = Path("tests/fixtures/pact_v86_blackwell_block_prices.json.gz")
    archive = json.loads(gzip.decompress(artifact.read_bytes()))
    oracle = [.03389411498407377, .018470180379697467, .011190813655050817, .0036950091636933965]
    budgets = [dict(resident_bytes=n*10**9) for n in (16, 18, 20, 24)]
    assert len(archive["blocks"]) == 232 and sum(map(len, archive["blocks"].values())) == 3824
    legal, measured, hidden, wires = {}, {}, {}, set()
    for name, rows in archive["blocks"].items():
        match = re.search(r"\.layers\.(\d+)\.", name)
        legal[name] = dict(layer=int(match[1]) if match else 40, choices=[])
        measured[name] = {}
        for fmt, size, loss in rows:
            legal[name]["choices"].append(dict(assignment={name: fmt}, resident_bytes=size))
            mates = [f for f, _, _ in rows if f.partition("_R")[0] == fmt.partition("_R")[0]]
            q = lambda f: int(weight_format(f).rpartition("_R")[2])
            if q(fmt) in (min(map(q, mates)), max(map(q, mates))):
                measured[name][fmt] = {"b2": loss}
                wires.add((name, weight_format(fmt)))
            else:
                hidden[name, fmt] = loss
    for step in range(4):
        result = propose(measured, legal, budgets, wires, scope=archive["scope_digest"],
                         fixed_bytes=archive["fixed_resident"], max_dp_work=0)
        if result["certified"]:
            break
        batches = result["next_batches"]
        assert batches
        for batch in batches[:max(1, len(batches)//2) if step == 0 else len(batches)]:
            for n, f in batch["missing_evals"]:
                measured[n][f] = {"b2": hidden[n, f]}
            wires.update(batch["missing_wires"])
    assert step > 0 and result["certified"]
    for release, reference in zip(result["releases"], oracle, strict=True):
        assert release["lower"] <= reference * (1 + 1e-9)
        assert release["incumbent"] < 1.005 * reference
        assert 0 <= release["relative_gap"] < .005


def test_calibration_interpolates_gap_scale_and_refuses_unseen_operator():
    from prismaquant.pact_continuous_surface import FitScope, Pilot, PilotCalibration

    scope = FitScope(FP8, resolve_activation_contract(FP8, FP8_T2), "dense", "up", "fit", "window")
    rows = []
    for layer in (0, 1):
        for gap, factor in ((64, 2.), (128, 4.)):
            c = curve("up", {512: 1., 512+gap: 1.}, family=FP8, activation=FP8_T2)
            rows.append(Pilot(layer, "calibrate", scope, c, 528, factor, 1, "b", "p"))
    model = PilotCalibration(rows, min_samples=2)
    target = curve("up", {512: 1., 608: 1.}, family=FP8, activation=FP8_T2)
    est = model.estimate(target, 528, scope, 2)
    assert 2. < est.upper < 4. and est.evidence_count == 4
    t1 = curve("up", {512: 1., 608: 1.}, family=FP8)
    unseen = FitScope(FP8, resolve_activation_contract(FP8), "dense", "up", "fit", "window")
    est = model.estimate(t1, 528, unseen, 2)
    assert (est.calibrated, est.lower, est.upper) == (False, 0., float("inf"))


def test_gated_pilot_knee_has_no_linear_trend():
    from math import log
    from prismaquant.pact_continuous_surface import FitScope, Pilot, PilotCalibration

    c = curve("projection", {512: 1., 768: 1.})
    scope = FitScope(BF, c.activation_contract, "dense", "projection", "draw", "window")
    rates = (576, 640, 704)
    pilots = [Pilot(layer, split, scope, c, q, truth, 1, "decision", str(q))
              for layer, split in enumerate(("fit", "fit", "gate", "gate", "calibrate", "calibrate"))
              for q, truth in zip(rates, (2., .25, 2.))]
    model = PilotCalibration(pilots, min_samples=2)
    centers = [model.estimate(c, q, scope, 6).center for q in rates]
    assert centers[1] < min(centers[0], centers[2])
    assert sum(map(log, centers)) == pytest.approx(3*log(2.))
    assert centers[0] == pytest.approx(centers[2])


def test_shared_table_incumbent_replays_six_bytes_and_keeps_unseeded_challenger(tmp_path):
    from prismaquant.commingling_receipt import OperatorScope
    from prismaquant.pact_continuous_campaign import continuous_proposals
    from prismaquant.pact_campaign_io import role_digest

    low, high = (f"{BF}_R{q}" for q in (512, 640))
    operators, rows, backings, templates, catalog, costs = {}, [], [], {}, {}, {}
    for unit in ("a", "b"):
        menu = []
        for f, q in ((low, 512), (high, 640)):
            key = f"{f}/{unit}"
            operators[key] = OperatorScope(0, (unit,), BF, "dense", resolve_activation_contract(BF), (unit,),
                                           (512,), 512, (q,), unit, {}, resolve_activation_contract(BF))
            backings.append((1, [(key, unit, "private")]))
            menu.append(dict(operators=[dict(operator=key, module=unit)], assignment={unit:f},
                             resident_bytes=[1 if f == low else 5]))
            part = put_wire(tmp_path, key.replace("/", "_"), key.encode())
            catalog.setdefault(f, {})[unit] = part
            costs.setdefault(unit, {})[f] = dict(b2=float(f == low), wire_sha256=role_digest([part["blob_sha256"]]))
        rows.append(menu)
        templates[f"{low}/{unit}"] = dict(member_order=[unit], roles=[dict(tensor=unit, rows=512)],
                                          source_roles=[dict(tensor=unit)])
    backings.append((4, [(f"{high}/{n}", n, "table") for n in costs]))
    receipt = acquisition_receipt(operators, backings)
    request = dict(reference_formats=dict.fromkeys(costs, low), budgets=[dict(resident_bytes=6)],
                   adaptive=dict(candidate_formats={n:[low] for n in costs}))
    def run():
        return continuous_proposals(request, templates, {n:[n] for n in costs}, costs, receipt,
            dict(fixed_resident=[0], blocks=rows), catalog, [], serving_rates=dict.fromkeys(templates, {512,640}),
            blob_directory=tmp_path, layer_indices={"a": 7, "b": 7}, fit_identity="draw")
    held = costs["b"].pop(high)
    request["adaptive"]["fit_identity"] = "wrong"
    with pytest.raises(ValueError, match="fit identity"):
        run()
    request["adaptive"]["fit_identity"] = "draw"
    for layers in ({"a": 7, "b": 8}, {"a": 7.}, {"unknown": 7}):
        request["adaptive"]["layers"] = layers
        with pytest.raises(ValueError, match="topology layer_index"):
            run()
    request["adaptive"]["layers"] = {"a": 7}
    open_gap = run()
    assert open_gap["next_batches"][0]["layer_bundle"] == 7
    assert high in open_gap["qualified_formats"]["b"]
    assert open_gap["acquisition"]["releases"][0]["dual_lower"] == 0.
    assert open_gap["acquisition"]["releases"][0]["incumbent"] == 1.
    assert ("b", high) in open_gap["next_batches"][0]["missing_evals"]
    request.update(timings=dict(dense={high: dict(score_seconds=3)}, load_seconds=1, teacher_seconds=6),
                   release_sharing=dict(budgets=request["budgets"], alpha=.25))
    shared = run()["acquisition"]
    batch, = shared["next_batches"]
    assert shared["sharing_pending"] and batch["early_stop_bounds"]["b"][high] == 1.25
    assert batch["marginal_seconds"] == 10
    request["adaptive"]["release_sharing"] = request["release_sharing"]
    request["release_sharing"] = None
    assert run()["acquisition"] == shared
    del request["adaptive"]["release_sharing"]
    costs["b"][high] = held
    release, = run()["acquisition"]["releases"]
    assert release["certified"] and release["assignment"] == {"a":high, "b":high}
    assert (release["incumbent"], release["resident_bytes"]) == (0., 6)
    request["budgets"] = [dict(resident_bytes=2)]
    tight, = run()["acquisition"]["releases"]
    assert tight["certified"] and tight["incumbent"] == tight["dual_lower"] == tight["lower"] == 2


@pytest.mark.parametrize("menu,pair_costs,expected_mixed,expected_b2", [
    ((f"{FP8}_R1088", f"{FP8}_R1152_S128"), ((1., 3.), (3., 1.)), None, 4.),
    ((f"{FP8}_R1088", f"{FP8}_R1152", f"{FP8}_R1216_S128"), ((1., 3., 5.), (3., 1., 0.)), (f"{FP8}_R1088", f"{FP8}_R1152"), 2.),
    ((f"{FP8}_R1088_S128", f"{FP8}_R1152_S128", f"{FP8}_R1216"), ((1., 3., 5.), (3., 1., 0.)), (f"{FP8}_R1088_S128", f"{FP8}_R1152_S128"), 2.),
])
def test_dense_e4m3_cohorts_exclude_cross_plane_mix_in_both_planners(tmp_path, menu, pair_costs, expected_mixed, expected_b2):
    from prismaquant.activation_operators import candidate_scale_group_k
    from prismaquant.commingling_receipt import OperatorScope
    from prismaquant.pact_campaign_io import role_digest
    from prismaquant.pact_campaign_roles import format_lane
    from prismaquant.pact_continuous_campaign import continuous_proposals
    from prismaquant.pact_v2_mixed_domain import _dense_window_bytes

    name, units = "model.layers.0.self_attn.qkv_proj", ("a", "b")
    act = resolve_activation_contract(FP8)
    launches = {"decode": ("kernel", "native_fused_window_dense_e4m3mma")}
    ref = menu[0]
    ref_q = format_lane(ref)[2]
    op = OperatorScope(0, (name,), FP8, "dense", act, units, (512, 512), 512, (ref_q, ref_q), name, launches, act)
    info = dict(member_order=units, format=ref, contract=act,
                roles=[dict(tensor=u, rows=512, role=u) for u in units],
                source_roles=[dict(tensor=u, rows=512, cols=512) for u in units])
    operators, rows, captures, catalog, costs = {}, [], [], {}, {u: {} for u in units}
    rates = set()
    for idx, fmt in enumerate(menu):
        q, k = format_lane(fmt)[2], candidate_scale_group_k(fmt)
        rates.add(q)
        key = f"{fmt}/{name}"
        operators[key] = OperatorScope(0, (name,), FP8, "dense", act, units, (512, 512), 512, (q, q), name, launches, act)
        rung = op.rung(q, k)
        nbytes = _dense_window_bytes(op, [rung, rung])
        rows.append(dict(operators=[dict(operator=key, module=name)], assignment=dict.fromkeys(units, fmt), resident_bytes=[nbytes]))
        captures.append((nbytes, [(key, name, "weight")]))
        catalog[fmt] = {}
        for u, vec in zip(units, pair_costs, strict=True):
            part = put_wire(tmp_path, f"{fmt}-{u}", f"{fmt}-{u}".encode())
            catalog[fmt][u] = part
            costs[u][fmt] = dict(b2=vec[idx], shape=[512, 512], wire_sha256=role_digest([part["blob_sha256"]]))
    receipt = acquisition_receipt(operators, captures)
    cap = max(r["resident_bytes"][0] for r in rows) * 2
    base_req = dict(platform="sm_121", reference_formats={name: ref}, budgets=[dict(resident_bytes=cap)], max_classes=4)
    serving = {f"{ref}/{name}": rates}
    direct = continuous_proposals(base_req, {f"{ref}/{name}": info}, {name: units}, costs, receipt,
                                  dict(fixed_resident=[0], blocks=[rows]), catalog, [],
                                  serving_rates=serving, blob_directory=tmp_path)
    direct_proposal, = direct["proposals"]
    assert direct_proposal["b2_fit"] == pytest.approx(expected_b2)
    if expected_mixed is None:
        assert len(set(direct_proposal["assignment"].values())) == 1
    else:
        assert direct_proposal["assignment"] == dict(zip(units, expected_mixed))
    adaptive = continuous_proposals(base_req | dict(adaptive=dict(candidate_formats={name: list(menu)})),
                                    {f"{ref}/{name}": info}, {name: units}, costs, receipt,
                                    dict(fixed_resident=[0], blocks=[rows]), catalog, [],
                                    serving_rates=serving, blob_directory=tmp_path)["acquisition"]
    release, = adaptive["releases"]
    if expected_mixed is None:
        assert release["certified"] and release["incumbent"] == pytest.approx(4.)
        assert adaptive["missing_censuses"] == [] and adaptive["pending_profile_modules"] == []
    else:
        assert [r["assignment"] for r in adaptive["missing_censuses"]] == [dict(zip(units, expected_mixed))]


def test_mixed_profile_request_uses_physical_member_floors():
    from prismaquant.pact_frontier_acquisition import propose

    lo, hi = f"{BF}_R512", f"{BF}_R640"
    domain = dict.fromkeys(("a", "b"), [lo, hi])
    block = dict(layer=0, choices=[dict(assignment=dict.fromkeys(domain, f), resident_bytes=size)
                                   for f, size in ((lo, 2), (hi, 6))], relaxed_formats=[domain],
                 member_byte_floors={u:{lo:1, hi:3} for u in domain})
    costs = {"a":{lo:{"b2":3.}, hi:{"b2":0.}}, "b":{lo:{"b2":0.}, hi:{"b2":2.}}}
    doc = propose(costs, {"block":block}, [{"resident_bytes":2}, {"resident_bytes":4}],
                  {(n, f) for n in domain for f in (lo, hi)})
    tight, open_gap = doc["releases"]
    assert tight["certified"] and tight["incumbent"] == tight["lower"] == 3.
    assert not open_gap["certified"]
    assert doc["missing_censuses"] == [dict(block="block", assignment={"a":hi, "b":lo}, profile="mixed")]


@pytest.mark.parametrize("cost,last", [(4096,512), (4098,544)])
def test_reopen_or_add_a_profile_at_no_charge(cost, last):
    storage = RoutedStorage(BF, resolve_activation_contract(BF), "sm_121", "value", 512, 512, (("a"*64,)*3,)*4)
    costs = [(4097,2149,101)]*2 + [(4197,2049,101), (cost,2149,1)]
    curves = {u: curve(u, dict(zip((512,528,544), costs[e] if u.endswith("down_proj") else (1,1,1))),
                       structure="routed_moe") for i,u in enumerate(experts()) for e in [i//3]}
    result = partition_experts(curves, storage, max_classes=3, byte_price=1).choice
    assert [result.assignments[f"a.experts.{e}.down_proj"] for e in range(4)] == [
        f"{BF}_R{q}" for q in (512,512,528,last)]


def test_verified_latency_excludes_challenger_before_bounds():
    from prismaquant.pact_frontier_acquisition import propose
    lo, hi = f"{BF}_R512", f"{BF}_R640"
    choices = [dict(assignment={"u":f}, resident_bytes=1, latency_ms=ms) for f,ms in ((lo,1), (hi,3))]
    doc = propose({"u":{lo:{"b2":1}, hi:{"b2":0}}}, {"b":dict(layer=0, choices=choices)},
                  [dict(resident_bytes=2, isolated_latency_ms=2)], {("u",lo), ("u",hi)})
    release, = doc["releases"]
    assert release["certified"] and release["lower"] == release["dual_lower"] == 1


def test_dense_mixed_census_retains_dominated_anchor():
    from prismaquant.pact_frontier_acquisition import propose
    lo, hi = f"{BF}_R512", f"{BF}_R640"
    domain = dict.fromkeys(("a","b"), [lo,hi])
    block = dict(layer=0, choices=[dict(assignment=dict.fromkeys(domain,lo), resident_bytes=2),
                                   dict(assignment=dict.fromkeys(domain,hi))], relaxed_formats=[domain])
    costs = {"a":{lo:{"b2":8.}, hi:{"b2":2.}}, "b":{lo:{"b2":.01}, hi:{"b2":7.}}}
    result = propose(costs, {"b":block}, [{"resident_bytes":10}], {(u,f) for u in domain for f in (lo,hi)})
    assert sorted(tuple(r["assignment"][u] for u in domain) for r in result["missing_censuses"]) == [(hi,lo),(hi,hi)]


def test_routed_requests_obey_class_and_assignment_byte_limits():
    from prismaquant.pact_frontier_acquisition import propose
    rates = [f"{BF}_R{q}" for q in (512,528,544)]
    groups = [(f"{i}.w1",f"{i}.w3") if p == 0 else (f"{i}.w2",) for i in range(3) for p in (0,1)]
    domain = {u:rates for group in groups for u in group}
    costs = {u:{f:{"b2":10*int(j != (int(u[0]) if u.endswith("w2") else 0))}
                for j,f in enumerate(rates)} for u in domain}
    block = dict(layer=0, structure="routed_moe", profile_groups=groups, max_classes=2,
                 choices=[dict(assignment=dict.fromkeys(domain,f), resident_bytes=9*(i+1)) for i,f in enumerate(rates)],
                 relaxed_formats=[domain], member_byte_floors=dict.fromkeys(domain, dict(zip(rates, (1,2,3)))))
    result = propose(costs, {"b":block}, [{"resident_bytes":10}], {(u,f) for u in domain for f in rates})
    mixed, = result["missing_censuses"]
    assert mixed["assignment"] == dict.fromkeys(domain,rates[0]) | {"1.w2": rates[1]}
    assert result["releases"][0]["lower"] <= 10


@pytest.mark.parametrize("count,extra,case,winners", [(4,0,"shared",()), (4,0,"distinct",()), (8,65535,"shared",()),
    (8,65536,"shared",(7,)), (8,65536,"reverse",(0,)), (8,131072,"shared",(6,7))])
def test_grouped_routed_acquisition_at_tight_caps(tmp_path, count, extra, case, winners):
    from tessera.alphabet import BF16_GRID
    from tessera.unit_artifact import build_unit_artifact
    from prismaquant.commingling_receipt import OperatorScope
    from prismaquant.pact_continuous_campaign import adaptive_proposals

    units = tuple(f"experts.{e}.w{p}" for e in range(count) for p in (1,3,2))
    act, rates, limit = resolve_activation_contract(BF), (256,768,1536), count//2
    tables = count if case == "distinct" else 1
    keys = tuple((f"{e % tables:064x}",)*3 for e in range(count))
    storage = RoutedStorage(BF, act, "sm_121", "value", 512, 512, keys)
    lo, mid, high = (f"{BF}_R{q}" for q in rates)
    ref = f"{lo}/m"
    info = dict(member_order=units, experts=count, hidden_size=512, intermediate_size=512, native_library="value")
    ops, rows, backings, catalog, costs = {}, [], [], {}, {u:{} for u in units}
    for j, q in enumerate(rates):
        fmt, key = f"{BF}_R{q}", f"{BF}_R{q}/m"
        ops[key] = OperatorScope(0, ("m",), BF, "routed_moe", act, units, (512,)*len(units), 512, (q,)*len(units), "m", {}, act)
        size = storage.parts([(q,q)]*count)[0]
        rows.append(dict(operators=[dict(operator=key,module="m")], assignment=dict.fromkeys(units,fmt), resident_bytes=[size]))
        backings.append((size, [(key,"m","stack")]))
        wires = [put_wire(tmp_path, f"{fmt}-{e}", build_unit_artifact(
            window_encoding(q,32+e), "w", BF16_GRID, q, fixture_id=None)[2]) for e in range(tables)]
        catalog[fmt] = {u:wires[i//3 % tables] for i,u in enumerate(units)}
        for i, u in enumerate(units):
            target = max(0,2-i//6) if case == "reverse" else min(2,i//6)
            costs[u][fmt] = dict(b2=abs(j-target) if u.endswith("w2") else j, wire_sha256=catalog[fmt][u]["blob_sha256"])
    cap = backings[0][0] + extra
    request = dict(platform="sm_121", reference_formats={"m":lo}, max_classes=limit, adaptive={}, budgets=[dict(resident_bytes=cap)])
    result = adaptive_proposals(request, {ref:info}, {"m":units}, costs, acquisition_receipt(ops, backings),
                                dict(fixed_resident=[0], blocks=[rows]), catalog, {ref:set(rates)}, tmp_path)["acquisition"]
    if not winners:
        assert result["certified"] and not result["missing_censuses"] and result["releases"][0]["lower"] == (2 if count == 4 else 10)
    else:
        mixed, = result["missing_censuses"]
        assert mixed["assignment"] == dict.fromkeys(units,lo) | {f"experts.{e}.w2":mid for e in winners}
    if len(winners) == 2:
        # Direct callers can supply only a whole-profile price. All additive costs then tie.
        from prismaquant.pact_frontier_acquisition import propose
        sizes = {lo:8, mid:12, high:20}
        block = dict(layer=0, structure="routed_moe", max_classes=limit, relaxed_formats=[dict.fromkeys(units, list(sizes))],
                     profile_groups=[group for i in range(0,24,3) for group in (units[i:i+2], units[i+2:i+3])],
                     profile_bytes=lambda a: sum(sizes[f] for f in a.values()),
                     choices=[dict(assignment=dict.fromkeys(units,f), resident_bytes=24*n) for f,n in sizes.items()])
        tied = propose(costs, {"m":block}, [dict(resident_bytes=200)], set(product(units,sizes)))
        assert tied["missing_censuses"] == [mixed]


def test_step1a_masked_arm_d_joint_price_and_discrete_soundness():
    from prismaquant.pact_frontier_acquisition import propose

    # Hide b's score and both mixed censuses. The unpriced (bytes, B2) floors
    # are (1, 10) and (10, 1). The visible seed lies on the same support line.
    lo, hi, seed, hidden = (f"{BF}_R{q}" for q in (512, 768, 1024, 640))
    costs = {"a": {lo: {"b2": 10}, hi: {"b2": 1}, seed: {"b2": 7}}, "b": {seed: {"b2": 0}}}
    wires = {(n, f) for n, menu in costs.items() for f in menu}
    block = dict(layer=0, choices=[dict(assignment={"a": seed, "b": seed}, resident_bytes=4)],
                 relaxed_formats=[{"a": [lo, hi], "b": [hidden]}], member_byte_floors={"a": {lo: 1, hi: 10}})
    caps = range(4, 11)
    for work in (0, 1000):
        result = propose(costs, {"m": block}, [dict(resident_bytes=c) for c in caps], wires, max_dp_work=work)
        for cap, row in zip(caps, result["releases"], strict=True):
            assert row["dual_lower"] == 11 - cap
            for masked in (0, 1, 20):
                optimum = min(v for b, v in [(4, 7), (1, 10+masked), (10, 1+masked)] if b <= cap)
                assert row["dual_lower"] <= row["lower"] <= optimum <= row["incumbent"]
    tight = propose(costs, {"m": block}, [dict(resident_bytes=4)], wires, max_dp_work=0)
    assert tight["certified"] and not tight["next_batches"]


def test_step1a_cell_cutoff_accounts_for_siblings_bytes_and_all_caps():
    from prismaquant.pact_frontier_acquisition import propose

    lo, hi = (f"{BF}_R{q}" for q in (512, 768))
    costs = {"a": {lo: {"b2": 7}}, "b": {lo: {"b2": 3}, hi: {"b2": 5}},
             "c": {lo: {"b2": 8}, hi: {"b2": 0}}}
    wires = {(n, f) for n, menu in costs.items() for f in menu}
    blocks = {"pair": dict(layer=0, choices=[dict(assignment=dict.fromkeys("ab", f), resident_bytes=b)
                                            for f, b in ((lo, 1), (hi, 2))]),
              "other": dict(layer=1, choices=[dict(assignment={"c": f}, resident_bytes=b)
                                              for f, b in ((lo, 1), (hi, 3))])}
    def cutoff(*caps):
        report = propose(costs, blocks, [dict(resident_bytes=c) for c in caps], wires, max_dp_work=0)
        return report["next_batches"][0]["early_stop_bounds"]["a"][hi]
    # At cap 4 the other block can save 8 B2 for 2 bytes. Forcing hi spends one byte.
    assert cutoff(4) == 1
    assert cutoff(4, 5) == 5
    costs["a"][hi] = dict(status="early_stopped_lower_bound", cost_source="early_stopped_lower_bound",
                          completed_windows=1, total_windows=2, b2_lower_bound=5)
    tied = propose(costs, blocks, [dict(resident_bytes=5)], wires)
    assert [r["assignment"] for r in tied["forced_exclusions"]] == [{"c": lo}]


def test_step1a_sharing_guard_keeps_the_whole_allowance_and_reopens_prefixes():
    from prismaquant.pact_frontier_acquisition import propose

    seed, other = (f"{BF}_R{q}" for q in (512, 640))
    block = dict(layer=0, choices=[dict(assignment={"u": f}, resident_bytes=i)
                                   for i, f in enumerate((seed, other), 1)])
    budgets = [dict(resident_bytes=i) for i in (1, 2)]
    costs = {"u": {seed: {"b2": 200}}}
    def plan(prefix, **policy):
        costs["u"][other] = dict(status="early_stopped_lower_bound", cost_source="early_stopped_lower_bound",
                                 completed_windows=1, total_windows=2, b2_lower_bound=prefix)
        return propose(costs, {"b": block}, budgets, {("u", seed)}, release_sharing=policy)
    for value in (199.5, 200.5, 201):
        # The independent stop could certify 200 against 199.5. A second allowance would compound.
        result = plan(value, alpha=[0, .005], budgets=budgets)
        assert not result["certified"] and not result["forced_exclusions"]
        batch, = result["next_batches"]
        assert batch["early_stop_bounds"]["u"][other] == 201
    result = plan(201.01, alpha=[0, .005], budgets=budgets)
    assert result["certified"] and not result["next_batches"]
    assert result["forced_exclusions"][0]["releases"][-1]["elimination_limit"] == 201
    # Neither a weighted solve nor a restricted release has the unrestricted B2 cap.
    for policy in [dict(budgets=budgets, gamma=1), dict(budgets=[dict(resident_bytes=3, formats={"b": [other]})])]:
        result = plan(300, **policy)
        assert not result["forced_exclusions"] and not result["next_batches"][0]["early_stop_bounds"]


def test_step1a_measured_marginal_cost_groups_layers_and_shares_teacher():
    from prismaquant.pact_frontier_acquisition import propose

    fmt, other, seed = (f"{BF}_R{q}" for q in (512, 640, 768))
    costs = {u: {seed: {"b2": 2}} for u in "abc"}
    inventory = {(u, seed) for u in costs} | {("b", other)}
    blocks = {u: dict(layer=layer, structure=kind, choices=[dict(assignment={u: v}, resident_bytes=1) for v in (seed, f)])
              for u, layer, kind, f in (("a", 0, "dense", fmt), ("b", 0, "dense", other), ("c", 1, "head", fmt))}
    timings = dict(teacher_seconds=7, load_seconds={"0": 4, "1": 3},
                   dense={fmt: dict(encode_seconds=2, score_seconds=1), other: dict(encode_seconds=5, score_seconds=2)},
                   head={fmt: dict(encode_seconds=20, score_seconds=12)})
    def run(width):
        return propose(costs, blocks, [dict(resident_bytes=3)], inventory, layers_per_shard=width,
                       timings=timings)["next_batches"]
    first, last = run(1)
    assert first["missing_evals"] == [("a", fmt), ("b", other)] and first["missing_wires"] == [("a", fmt)]
    assert first["marginal_seconds"] == 16 and last["marginal_seconds"] == 42
    assert run(2)[0]["marginal_seconds"] == 51
    del timings["load_seconds"]["1"]
    assert run(2)[0]["marginal_seconds"] == 49
    blocks["c"]["layer"] = -1
    assert [batch["marginal_seconds"] for batch in run(1)] == [16, 40]
    for invalid in (None, -1, float("nan"), float("inf"), True):
        timings["load_seconds"]["-1"] = invalid
        with pytest.raises(ValueError, match="invalid marginal seconds"):
            run(1)
    del timings["load_seconds"]["-1"]
    timings["dense"][fmt]["encode_seconds"] = 100
    assert run(1)[0]["missing_evals"] == [("c", fmt)]
    timings["dense"][fmt]["encode_seconds"] = -1
    with pytest.raises(ValueError, match="invalid marginal seconds"):
        run(1)


def test_step1a_routed_support_and_every_forced_price_match_enumeration():
    from fractions import Fraction
    from prismaquant.pact_campaign_roles import format_lane
    from prismaquant.pact_frontier_acquisition import _mixed_choices

    # The lower q256 happens to use more private bytes. At price 1 all single-class profiles tie.
    a, b, c = rates = [f"{BF}_R{q}" for q in (512, 640, 768)]
    groups = [("g", "u"), ("d",), ("G", "U"), ("D",)]
    domain = dict.fromkeys("gudGUD", rates)
    sizes, losses = {a: 10, b: 1, c: 4}, {a: 1, b: 10, c: 7}
    block = dict(layer=0, structure="routed_moe", max_classes=2, profile_groups=groups,
                 member_byte_floors=dict.fromkeys(domain, sizes), class_opening_bytes={format_lane(a)[:2]: 3})
    def cell(n, f):
        return Fraction(losses[f]), Fraction(losses[f]+1), False
    priced, alternatives = set(), []
    for g, d, h, e in product(rates, repeat=4):
        assignment = dict(g=g, u=g, d=d, G=h, U=h, D=e)
        if (g, d, h, e) in ((b, b, b, b), (b, a, b, b), (a, a, a, a)):
            priced.add(tuple(sorted(assignment.items())))
        else:
            size = sum(sizes[f] for f in assignment.values()) + (3 if (g, d) != (h, e) else 0)
            alternatives.append((size, sum(losses[f] for f in assignment.values()), assignment))
    support, = (r["unpriced"] for r in _mixed_choices(block, domain, cell, priced, [100]) if r.get("relaxation"))
    for price in map(Fraction, (0, "2/3", 1, "4/3", 2)):
        forced = dict.fromkeys(product(domain, rates), float("inf"))
        winner = support(price, "lower", forced)
        points = [(loss + price*size, size, loss, row) for size, loss, row in alternatives]
        _, size, loss = min(p[:3] for p in points)
        assert winner == (size, loss)
        assert support(price, "statistical") == (size, loss+6)
        for (unit, fmt), actual in forced.items():
            assert actual == min(v for v, _, _, row in points if row[unit] == fmt)


def test_step1a_cutoff_uses_an_unrequested_mixed_completion():
    from prismaquant.pact_frontier_acquisition import propose

    lo, mid, hi = [f"{BF}_R{q}" for q in (512, 640, 768)]
    costs = {"a": {lo: {"b2": 8}, mid: {"b2": 0}}, "b": {lo: {"b2": 2}, mid: {"b2": 3}, hi: {"b2": 9}}}
    wires = {(u, f) for u in costs for f in costs[u]}
    # Request a/hi via the explicit hi row. Its best sibling is b/lo, absent from the request.
    choices = [dict(assignment=dict.fromkeys("ab", f), resident_bytes=1) for f in (lo, hi)]
    block = dict(layer=0, choices=choices, relaxed_formats=[{"a": [lo, mid, hi], "b": [lo, mid, hi]}])
    plan = propose(costs, {"pair": block}, [dict(resident_bytes=1)], wires)
    assert plan["next_batches"][0]["early_stop_bounds"]["a"][hi] == 8
