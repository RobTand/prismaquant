"""CPU fixtures for PACT scale groups. One worker, 1 GiB, two 256 by 256 roles."""
from types import SimpleNamespace

import pytest
from tessera.fused_frame import pack_fused
from tessera.metadata import FP8_T2, NVFP4_T2

from prismaquant import activation_operators as operators
from prismaquant.activation_operators import base_rate_format, candidate_format, candidate_scale_group_k, weight_format
from prismaquant.commingling_receipt import OperatorScope, ScaleRung
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.format_registry import get_format
from prismaquant.pact_campaign_plan import format_entry
from prismaquant.pact_campaign_roles import format_lane, module_role_formats, role_expert_metadata
from prismaquant.pact_platform_tiers import format_operator
from prismaquant.pact_v2_binder import WorkloadCaps, decode_workload, replay_pareto_v2, solve_and_publish_v2
from prismaquant.pact_v2_mixed_domain import DenseMixedSpec, RoutedMixedSpec, _dense_window_bytes, _routed_total, routed_profiles
from prismaquant.pact_v2_schedule_builder import BlockTopology, ModelTopology, build_physical_schedule, write_physical_schedule
from prismaquant.tessera_formats import (
    artifact_bpp, lut_scale_bits_q256, lut_scale_bytes, parse_tessera_format_name, wire_overhead_q256,
)
from prismaquant.tessera_legal_domain import byte_account
from tests.pact_mixed_fixtures import backing, controls, routed_case, seal, setup_scope, trial
from tests.pact_timing_fixtures import pin_dense_controls
from tests.pact_v2_fixtures import D, FP4, FP8

RATES = (256, 384, 512, 640, 768)
GROUPS = (256, 128, 64, 32, 16)
STATIC = "e2m1_group16_ue4m3_static"


@pytest.mark.parametrize("k,bits,size", [(16,64,2048), (32,32,1024), (64,16,512), (128,8,256), (256,4,128)])
def test_candidate_recipe_and_exact_prices(k, bits, size):
    plain = FP4 + "_R256"
    weight = plain + f"_S{k}"
    for operator in (None, STATIC, NVFP4_T2):
        name = weight + ("@" + operator if operator else "")
        assert candidate_scale_group_k(name) == k
        assert base_rate_format(name) == plain and weight_format(name) == weight
        assert candidate_format(plain, operator, scale_group_k=k) == candidate_format(name) == (
            name if operator == NVFP4_T2 else weight)
        assert format_operator(name) == (FP4, operator or STATIC)
        assert format_lane(candidate_format(name)) == (FP4, operator or STATIC, 256)
        assert parse_tessera_format_name(name) == parse_tessera_format_name(plain)
        assert format_entry(name)["scale_group_k"] == k
    with pytest.raises(ValueError, match="noncanonical"):
        format_lane(f"{weight}@{STATIC}")
    shape = 256, 256
    assert lut_scale_bits_q256(k) == bits and lut_scale_bytes(*shape, k) == size
    assert wire_overhead_q256(name, rung=256, shape=shape) - wire_overhead_q256(plain, rung=256, shape=shape) == bits - 64
    assert 256 * (artifact_bpp(name, 256, shape=shape) - artifact_bpp(plain, 256, shape=shape)) == bits - 64
    account = byte_account(name, 256, shape)
    assert account.scale_bytes == size
    assert get_format(name).group_size == k
    assert get_format(name).bits_for_shape(shape) == account.total_bytes * 8
    assert get_format(name).bits_for_shape(shape) - get_format(plain).bits_for_shape(shape) == (size - 2048) * 8
    with pytest.raises(ValueError, match="conflicting"):
        candidate_format(name, scale_group_k=16 if k != 16 else 32)


@pytest.mark.parametrize("fmt", [FP4 + "_R512_S" + k for k in ("0", "8", "24", "512", "016", "abc", "")]
                         + [f"TESSERA_{f}_R512_S32" for f in ("BF16_K1", "INT8_K1", "E2M1_K1")] + [FP4 + "_G1_S16"])
def test_refuse_unknown_scale(fmt):
    for parse in (candidate_scale_group_k, base_rate_format, candidate_format, format_operator, format_lane,
                  parse_tessera_format_name):
        with pytest.raises(ValueError):
            parse(fmt)


def test_legacy_and_uniform_routed_prices():
    fmt = FP4 + "_R512"
    assert candidate_scale_group_k(fmt) is None and candidate_format(fmt, STATIC) == base_rate_format(fmt) == fmt
    assert codec.encoded(format_entry(fmt)) == b'{"grid":"E2M1x2","q256":512}'
    op = SimpleNamespace(family=FP4, activation_contract=NVFP4_T2, structure="dense", role_rows=(256,), columns=256)
    baseline = _dense_window_bytes(op, [512])
    def price(q):
        return _routed_total(FP4, NVFP4_T2, None, 1, 256, 256, (((q, q), 2),))
    for k, saving in zip(GROUPS, (1920, 1792, 1536, 1024, 0), strict=True):
        rung = ScaleRung(512, k)
        assert _dense_window_bytes(op, [rung]) == baseline - saving
        assert price(rung) == price(512) - 6 * saving


def test_same_rate_experts_have_distinct_scale_profiles(monkeypatch):
    from tessera import expert_classes

    roles = [dict(tensor=f"m.{e}.{p}_proj.weight", role=p+"_proj", expert=e, q256=512, rows=256, cols=256,
                  scale_group_k=k) for e, k in enumerate((256,16)) for p in ("gate", "up", "down")]
    units = {r["tensor"]: r["tensor"][:-7] for r in roles}
    module = dict(family="TESSERA_NVFP4", roles=roles, structure="routed_moe")
    assert operators.e2m1_per_class_scale_group_k_supported()
    monkeypatch.setattr(operators, "e2m1_per_class_scale_group_k_supported", lambda: False)  # a producer before C6
    with pytest.raises(ValueError, match="mixed scale_group_k"):
        module_role_formats(module, units)
    with pytest.raises(ValueError, match="mixed scale_group_k"):
        routed_profiles(FP4, tuple(units.values()), 256, [512]*6, scale_groups=[256]*3+[16]*3)

    legacy = _routed_total(FP4, NVFP4_T2, None, 1, 256, 256, (((512, 512), 2),))
    def build(rates, *, scale_group_k):
        assert rates == {"w13": [[512,512]]*2, "w2": [[512]]*2}
        assert scale_group_k == {"w13": [[256,256],[16,16]], "w2": [[256],[16]]}
        return dict(expert_ids=[1,0], expert_classes=[dict(scale_group_k=k) for k in (16,256)])

    monkeypatch.setattr(operators, "e2m1_per_class_scale_group_k_supported", lambda: True)
    monkeypatch.setattr(expert_classes, "build_expert_metadata", build)
    formats, _ = module_role_formats(module, units)
    assert list(formats.values()) == [FP4 + "_R512_S256"] * 3 + [FP4 + "_R512_S16"] * 3
    profiles = routed_profiles(FP4, tuple(units.values()), 256, [512]*6, scale_groups=[256]*3+[16]*3)
    assert len(set(profiles)) == 2
    mixed = _routed_total(FP4, NVFP4_T2, None, 1, 256, 256, tuple((p, 1) for p in profiles))
    assert mixed == legacy - 3 * (2048 - 128) + 2 * 4
    roles[1]["scale_group_k"] = 16
    with pytest.raises(ValueError, match="gate and up"):
        role_expert_metadata(roles)


def test_scope_keeps_default_group_separate_from_format_identity(tmp_path):
    raw = setup_scope(tmp_path, "pair", ("gate", "up"), [512], family=FP4, contract=NVFP4_T2)
    row = raw["scope"]["operators"]["512/pair"]
    op = OperatorScope.parse(dict(row, default_scale_group_k=128, reference_scale_group_k=[None, 64]))
    assert op.coordinates == (ScaleRung(512, 128, False), ScaleRung(512, 64))
    assert op.formats == (f"{FP4}_R512@{NVFP4_T2}", f"{FP4}_R512_S64@{NVFP4_T2}")
    with pytest.raises(ValueError, match="ambiguous"):
        op.candidate(512)


def test_scale_budget_solve_and_replay(tmp_path):
    """The hot projection only fits with the cold projection at R256_S256."""
    module, roles = "pair", ("gate", "up")
    raw = setup_scope(tmp_path, module, roles, RATES, family=FP4, contract=NVFP4_T2)
    lane = raw["scope"]["operators"]["256/pair"]["launches"][D]
    deltas = controls(lane, [(q, i) for i, q in enumerate(RATES)])
    model = dict(kind="lane_additive_fused_v1", predicate="executed_lane_and_role_rungs_v1", operator="256/pair",
                 phase=D, lane=lane, reference_tuple=[256]*2, reference_ticks=10, covered_rungs=[RATES]*2,
                 role_deltas=[deltas]*2, held_out=[trial(lane, [384,512], 13)])
    raw["fused_models"] = [model]
    pin_dense_controls(tmp_path, raw, model, [([256,256], 10)] + [
        (pair, 10+i) for i,q in enumerate(RATES) if i for pair in ([q,256],[256,q])])
    menu, frames, blobs, times, loss = [], {}, {}, {}, {m:{} for m in roles}
    for i, (q,k) in enumerate(zip(RATES,GROUPS,strict=True)):
        fmt = f"{FP4}_R{q}_S{k}@{NVFP4_T2}"
        key = f"{q}/pair"
        raw["scope"]["operators"][key]["reference_scale_group_k"] = [k,k]
        times[D,key] = 10 + 2*i
        menu.append((str(q),fmt))
        body = (8192,12288,16384,20480,24576)[i]
        size = body + (128,256,512,1024,2048)[i]
        for j, m in enumerate(roles):
            raw["resident_inventory"].append(backing(key,module,f"tessera_a4_roles.{j}.words",size))
            loss[m][fmt] = (4-i) * (100 if j else 1)
            blobs[m,fmt] = size
        frames[module,fmt] = len(pack_fused([(m,256,bytes(size)) for m in roles]))
    receipt, ref = seal(tmp_path, raw)
    topo = ModelTopology((BlockTopology(0,module,module,roles,"input",module),),())
    built = build_physical_schedule(topo, receipt, loss, frames, times, candidate_formats=menu, byte_scope="frames",
                                    mixed_specs={0:DenseMixedSpec(roles)}, role_blob_bytes=blobs)
    cap = 8320 + 26624
    wire = len(pack_fused([("gate",256,bytes(8320)), ("up",256,bytes(26624))]))
    inputs = dict(receipt=ref, expected_scope=raw["scope"], schedule=write_physical_schedule(built,tmp_path/"schedule"),
                  workload=decode_workload(), caps=WorkloadCaps(wire,(cap,),None,None), objective="decode_ms")
    doc = solve_and_publish_v2(**inputs)
    assert doc["status"] == "complete", doc
    point, = doc["points"]
    assert point["assignment"] == {"gate":menu[0][1], "up":menu[-1][1]}
    assert (point["resident_by_rank"], point["wire_bytes"], point["phase_ticks"]) == ([cap], wire, [14])
    encoded = codec.encoded(doc)
    assert len(replay_pareto_v2(doc, encoded, bytes_sha256hex(encoded), point_id=None, **inputs)) == 1


@pytest.mark.parametrize("family,operator,fine,delta", [(FP4,NVFP4_T2,16,-5760), (FP8,FP8_T2,32,768)])
def test_per_expert_budget_solve(tmp_path, monkeypatch, family, operator, fine, delta):
    from tessera import expert_classes

    receipt, ref, (use,), losses, blobs, size = routed_case(tmp_path, family, 2, True, scale_groups=(256,fine))
    module = use.module
    low, high = (f"{family}_R{q}_S{k}@{operator}" for q,k in ((768,256),(1024,fine)))
    cap = size([(768,768),(1024,1024)]) + delta
    topology = ModelTopology((BlockTopology(0,module,module,use.members,"input",module),),())
    original = expert_classes.build_expert_metadata
    def build(rates, *, scale_group_k=None):
        if scale_group_k:
            assert scale_group_k == {g:[[256 if q == 768 else fine for q in row] for row in rows]
                                     for g,rows in rates.items()}
        return original(rates)
    monkeypatch.setattr(operators, "e2m1_per_class_scale_group_k_supported", lambda: True)
    monkeypatch.setattr(expert_classes, "build_expert_metadata", build)
    built = build_physical_schedule(topology, receipt, losses, {(module,low):212, (module,high):218},
        {(D,use.operator):100, (D,"1024/"+module):101}, candidate_formats=[("768",low),("1024",high)],
        mixed_specs={0:RoutedMixedSpec("per_expert")}, role_blob_bytes=blobs, byte_scope="frames")
    inputs = dict(receipt=ref, expected_scope=ref.read_json()["scope"], workload=decode_workload(),
                  schedule=write_physical_schedule(built,tmp_path/"schedule"),
                  caps=WorkloadCaps(215,(cap,),None,None), objective="decode_ms")
    doc = solve_and_publish_v2(**inputs)
    assert doc["status"] == "complete", doc
    point, = doc["points"]
    assert point["assignment"] == {m:low if i < 3 else high for i,m in enumerate(use.members)}
    assert (point["resident_by_rank"], point["wire_bytes"]) == ([cap], 215)
    raw = codec.encoded(doc)
    assert len(replay_pareto_v2(doc, raw, bytes_sha256hex(raw), point_id=None, **inputs)) == 1
