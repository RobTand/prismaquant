"""PACT proposal oracles. Each test uses one CPU and less than 2 GiB."""
from copy import deepcopy
from hashlib import sha256
from itertools import product
from math import exp

import pytest

from prismaquant.activation_operators import FP8_T2, NVFP4_T2, candidate_format, resolve_activation_contract
from prismaquant.pact_continuous_surface import (
    B2Curve,
    Choice,
    continuous_domain,
    plan_ondemand_wire_targets,
    sparse_pact_anchors,
    water_fill,
)
from prismaquant.pact_stage2_affine import AffineLatency, affine_observation, replay_affine_prices

BF = "PQ_BF16"
FP4 = "PQ_FP4"
FP8 = "PQ_FP8"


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


def test_affine_uniform_qwen4_measured_provenance_and_refusals():
    # v86-optb/stage2/joined-opta isolated.json, layer 0 linear_attn.out_proj, decode.
    measured = [0.033850000239908695,0.03630800126120448,0.04609600058756769]
    pins = ["93d2155b68e594f4fec044538823d14d005b5c6ad6f0d0f7f1348ae1e47774da",
            "6374eb1c8aef31a474a3a719d30935b5da8b4c4ded9860ed13df534f3c60b6ef",
            "bc0e6872454d62805337464d5aca63099515872a7356498a144139a5fa05e444"]
    anchors = [dict(q256=q,ms=m,ci95_halfwidth_ms=0.,trials_sha256=[p]) for q,m,p in zip((512,640,768),measured,pins)]
    cell = dict(family=FP4,activation_contract=NVFP4_T2,phase="decode",structure="dense",
                launch=["fixture::dense_fp4_t2","native_fused_window_dense_e2m1_t2"],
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
def test_noisy_pact_surface_retains_probe_values_and_refuses_off_grid(currency):
    from prismaquant.quality_prefill_population import RateDomain
    from prismaquant.rate_surface import ChordRateSurface, RateSurfaceError

    domain = RateDomain("PQ_BF16", tuple(range(512, 897, 16)), ())
    s = ChordRateSurface("expert", domain.family, "routed_moe", currency, (512, 640, 768, 896),
                         (1e-8, 3e-9, 3.5e-9, 2e-9), (0.,) * 4,
                         resolve_activation_contract(domain.family), domain=domain)
    assert s.predict(640) == 3e-9 and s.predict(768) == 3.5e-9
    assert s.predict(656) >= s.predict(672) >= s.predict(688) >= s.predict(896)
    with pytest.raises(RateSurfaceError, match="outside the supplied domain"):
        s.predict(655)
    with pytest.raises(RateSurfaceError, match="stderr"):
        ChordRateSurface("e", domain.family, "dense", "b", (512, 768), (1., .5), (0., -1.))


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
    from prismaquant import rate_surface as rs

    surface = rs.second_moment_surface_from_probes("u", "PQ_FP8", "tight", "b2", resolve_activation_contract("PQ_FP8"),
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
