"""PACT FP8 scale tests. One CPU worker, 2 GiB, 256-column fixtures."""
from fractions import Fraction
from types import SimpleNamespace

import pytest
from tessera.manifest import ScalePlaneKind
from tessera.metadata import REGDIRECT_LIBRARY

from prismaquant import activation_operators as ops
from prismaquant.commingling_receipt import OperatorScope, ScaleRung
from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.format_registry import get_format
from prismaquant.layer_config import canonicalize_format
from prismaquant.pact_campaign_mixed import modeled_frame, wire_cells
from prismaquant.pact_campaign_plan import deployed, format_entry, manifest_role_formats
from prismaquant.pact_campaign_roles import format_lane, mixed_representative, module_role_formats, tier_admits
from prismaquant.pact_embedding import lookup_bytes
from prismaquant.pact_exact_v2 import (
    Caps, EdgeFactor, Limits, PactV2Problem, PlacementRule, PricedBlockOption, PricedExecutionPlan,
    price_assignment, solve_pact_v2,
)
from prismaquant.pact_expert_classes import RoutedStorage
from prismaquant.pact_platform_tiers import platform_tier, tier_admits_format
from prismaquant.pact_stage2_affine import arm_cell
from prismaquant.pact_v2_mixed_domain import _dense_window_bytes, _routed_total, routed_profiles
from prismaquant.pact_v2_schedule_builder import BlockTopology
from prismaquant.tessera_formats import (
    TesseraFormatError, artifact_bpp, mx_scale_bits_q256, mx_scale_bytes, pricing_family,
    tessera_served_wire_recipe, tessera_wire_recipe, wire_overhead_q256,
)
from prismaquant.tessera_legal_domain import byte_account
from tests.pact_v2_fixtures import BF, D, FP4, FP8, op_row
from tests.pact_export_fixtures import do_export

BASE = FP8 + "_R1024"
MOE = "model.layers.0.mlp.experts"
MEMBERS = tuple(f"{MOE}.{e}.{p}_proj" for e in range(2) for p in ("gate", "up", "down"))
DYNAMIC = "fp8_per_token_dynamic"
SIZES = [(32, 64, 2048), (64, 32, 1024), (128, 16, 512), (256, 8, 256)]


def dense(family, roles=1):
    return SimpleNamespace(family=family, structure="dense", activation_contract=ops.resolve_activation_contract(family),
                           role_rows=(256,)*roles, columns=256, launches={D: ("kernel", "native_fused_window_dense_e4m3mma")})


def routed(q, contract=DYNAMIC):
    return _routed_total(FP8, contract, "e4m3mma", 1, 256, 256, (((q, q), 2),))


@pytest.mark.parametrize("k,bits,size", SIZES)
def test_exact_fp8_prices_and_identity(k, bits, size):
    fmt = f"{BASE}_S{k}"
    for operator in (None, ops.FP8_T2):
        name = fmt + ("@" + operator if operator else "")
        assert ops.candidate_format(BASE, operator, scale_group_k=k) == ops.candidate_format(name) == name
        assert ops.candidate_activation(name) == operator
        assert ops.base_rate_format(name) == BASE and ops.weight_format(name) == fmt
        assert format_lane(name) == (FP8, operator or DYNAMIC, 1024)
        assert canonicalize_format(get_format(name).autoround_config()) == name
    with pytest.raises(ValueError, match="noncanonical"):
        format_lane(f"{fmt}@{DYNAMIC}")
    assert format_entry(fmt) == dict(grid="E4M3", q256=1024, scale_group_k=k)
    assert mx_scale_bits_q256(k) == bits and mx_scale_bytes(256, 256, k) == size
    recipe = tessera_served_wire_recipe(fmt, 1024, structure="dense", refuse_unattested=False)
    assert recipe.scale_plane is ScalePlaneKind.MX and recipe.to_config()["scale_plane"] == "mx"
    shape = (256, 256)
    assert wire_overhead_q256(fmt, rung=1024, shape=shape) - wire_overhead_q256(BASE, rung=1024, shape=shape) == bits - 16
    assert 256 * (artifact_bpp(fmt, 1024, shape=shape) - artifact_bpp(BASE, 1024, shape=shape)) == bits - 16
    account = byte_account(fmt, 1024, shape)
    base = byte_account(BASE, 1024, shape)
    assert (base.scale_plane, base.scale_bytes) == ("channel", 512)
    assert (account.scale_plane, account.scale_bytes, account.total_bytes) == ("mx", size, base.total_bytes + size - 512)
    assert get_format(fmt).bits_for_shape(shape) == 8 * account.total_bytes
    assert lookup_bytes(fmt, shape, 1)[0] - lookup_bytes(BASE, shape, 1)[0] == size - 1024
    q = ScaleRung(1024, k)
    assert _dense_window_bytes(dense(FP8, 2), [q, 1024]) - _dense_window_bytes(dense(FP8, 2), [1024]*2) == size - 1024
    for contract, library in ((DYNAMIC, "e4m3mma"), (ops.FP8_T2, REGDIRECT_LIBRARY)):
        storage = RoutedStorage(FP8, contract, "sm_121", library, 256, 256, (("a"*64,)*3,)*2)
        channel, metadata = storage.parts([(1024, 1024)]*2)
        assert "scale_group_k" not in metadata["expert_classes"][0]
        assert storage.parts([(q, q)]*2)[0] == channel + 6*(size-1024)
        assert routed(q, contract) - routed(1024, contract) == 6*(size-1024)


def test_native_pricing_requires_the_byte_delta(monkeypatch):
    from tessera import resident_pricing
    from prismaquant import pact_v2_mixed_domain as mixed

    probe = mixed._mx_pricing.__wrapped__
    def old(family, *, half=16, **shape):
        return 4 * shape["rows"]
    monkeypatch.setattr(resident_pricing, "routed_window_unit_resident_bytes", old)
    assert probe()[0] == ()
    def native(family, *, half=16, scale_plane=ScalePlaneKind.CHANNEL, **shape):
        return shape["rows"] * (shape["cols"]//half if scale_plane == ScalePlaneKind.MX else 4)
    monkeypatch.setattr(resident_pricing, "routed_window_unit_resident_bytes", native)
    assert probe()[0] == ("half", "scale_plane")


def test_tiers_and_legacy_defaults():
    assert ops.MX_SCALE_GROUP_KS == (32, 64, 128, 256) and ops.FP8_MX_SCALE_GROUP_KS == (128, 256)
    assert ops.LUT_SCALE_GROUP_K == (16, 32, 64, 128, 256)
    for tier, groups in (("blackwell", (None, 32, 64, 128, 256)), ("fp8", (None, 128, 256)), ("a16", ())):
        for target in (tier, *platform_tier(tier).hardware_targets):
            for k in (None, 32, 64, 128, 256):
                fmt = ops.candidate_format(BASE, scale_group_k=k)
                assert tier_admits_format(target, fmt) == tier_admits(target, fmt) == (k in groups)
    assert mixed_representative([BASE, BASE+"_S128", BASE+"_S32"]) == BASE+"_S32"
    assert pricing_family(FP8, 1024, None)[1] is pricing_family(BF, 1024, None)[1] is None
    assert pricing_family(FP4, 512, None)[1] == 16
    assert tessera_wire_recipe(BASE).scale_plane is ScalePlaneKind.CHANNEL
    assert codec.encoded(format_entry(BASE)) == b'{"grid":"E4M3","q256":1024}'
    assert codec.encoded(format_entry(BF+"_R1024")) == b'{"grid":"BF16","q256":1024}'
    assert codec.encoded(format_entry(FP4+"_R512")) == b'{"grid":"E2M1x2","q256":512}'


def test_reject_scale_errors():
    assert mx_scale_bytes(3, 256, 32) == 24
    for invalid in (0, 16, 512, True, 128.0, "128"):
        with pytest.raises(TesseraFormatError):
            mx_scale_bits_q256(invalid)
        with pytest.raises(TesseraFormatError):
            mx_scale_bytes(3, 256, invalid)
    for rows, cols in ((0, 256), (True, 256), (3, 0), (3, 256.), (3, 192)):
        with pytest.raises(TesseraFormatError):
            mx_scale_bytes(rows, cols, 128)
    for name in [BASE+"_S"+s for s in ("", "0", "16", "512", "032", "32x", "32_S64")] + [
            f+"_R1024_S32" for f in (BF, "INT8", "TESSERA_INT8_K1", "TESSERA_E2M1_K1")]:
        with pytest.raises(ValueError):
            ops.candidate_scale_group_k(name)
    for family, k in ((FP8, 16), (BF, 128), (FP4, False)):
        with pytest.raises(TesseraFormatError):
            pricing_family(family, 1024, k)
    for name, recipe in ((BASE, tessera_wire_recipe(BASE+"_S128")), (BASE+"_S128", tessera_wire_recipe(BASE))):
        with pytest.raises(TesseraFormatError, match="MX"):
            artifact_bpp(name, 1024, recipe=recipe, shape=(256, 256))


def roles(groups):
    return [dict(tensor=m+".weight", role=m.split(".")[-1], rows=256, cols=256, q256=1024, expert=i//3,
                 **({"scale_group_k": k} if (k := groups[i//3]) else {})) for i,m in enumerate(MEMBERS)]


def test_mixed_planes_refused_at_each_routed_boundary(tmp_path):
    rows = roles((None, 128))
    units = {r["tensor"]: m for r,m in zip(rows, MEMBERS)}
    choices = {m: BASE if i < 3 else BASE+"_S128" for i,m in enumerate(MEMBERS)}
    mixed = [None]*3 + [128]*3
    op = op_row(FP8, MOE, MEMBERS, [1024]*6) | dict(reference_scale_group_k=mixed)
    assert OperatorScope.parse(op).formats == tuple(choices.values())
    with pytest.raises(ValueError, match="CHANNEL"):
        OperatorScope.parse(dict(op, structure="routed_moe"))
    with pytest.raises(ValueError, match="CHANNEL"):
        module_role_formats(dict(family="TESSERA_FP8", roles=rows, source_layout="unpacked_per_expert"), units)
    with pytest.raises(ValueError, match="CHANNEL"):
        manifest_role_formats(dict(family="TESSERA_FP8", roles=rows, source_layout="unpacked_per_expert"))
    with pytest.raises(ValueError, match="CHANNEL"):
        routed_profiles(FP8, MEMBERS, 256, [1024]*6, scale_groups=mixed)
    q = ScaleRung(1024, 128)
    storage = RoutedStorage(FP8, DYNAMIC, "sm_121", "e4m3mma", 256, 256, (("a"*64,)*3,)*2)
    with pytest.raises(ValueError, match="CHANNEL"):
        storage.parts([(1024,1024), (q,q)])
    with pytest.raises(ValueError, match="CHANNEL"):
        _routed_total(FP8, DYNAMIC, "e4m3mma", 1, 256, 256, (((1024, q), 2),))
    with pytest.raises(ValueError, match="CHANNEL"):
        modeled_frame(SimpleNamespace(assignment=choices), MEMBERS,
                      {(m, choices[m]): ([row], []) for m,row in zip(MEMBERS, rows)}, [], MOE, 1, default_k=64)
    with pytest.raises(ValueError, match="CHANNEL"):
        do_export(tmp_path, MOE, choices, routed=True, scale_group_k=64)


def test_heterogeneous_mx_classes(tmp_path, monkeypatch):
    from tessera import expert_classes

    ks = [32]*3 + [128]*3
    with pytest.raises(ValueError, match="mixed scale_group_k"):
        routed_profiles(FP8, MEMBERS, 256, [1024]*6, scale_groups=ks)
    build = expert_classes.build_expert_metadata
    def metadata(rates, *, scale_group_k=None):
        if scale_group_k:
            assert scale_group_k == dict(w13=[[32, 32], [128, 128]], w2=[[32], [128]])
        return build(rates)
    monkeypatch.setattr(ops, "e2m1_per_class_scale_group_k_supported", lambda: True)
    monkeypatch.setattr(expert_classes, "build_expert_metadata", metadata)
    profiles = routed_profiles(FP8, MEMBERS, 256, [1024]*6, scale_groups=ks)
    storage = RoutedStorage(FP8, DYNAMIC, "sm_121", "e4m3mma", 256, 256, (("a"*64,)*3,)*2)
    assert storage.parts(profiles)[0] - storage.parts([(1024, 1024)]*2)[0] == 1536
    total = _routed_total(FP8, DYNAMIC, "e4m3mma", 1, 256, 256, tuple((p, 1) for p in profiles))
    assert total - routed(1024) == 1536
    choices = {m: f"{BASE}_S{k}" for m,k in zip(MEMBERS, ks)}
    inputs, topo, entries = do_export(tmp_path, MOE, choices, routed=True)
    assert entries[MOE]["scale_group_k"] == 32
    assert entries[MOE]["unit_scale_group_k"] == dict.fromkeys(MEMBERS[3:], 128)
    manifest = dict(modules={MOE: dict(family="TESSERA_FP8", roles=roles((32,128)), source_layout="unpacked_per_expert")})
    assert deployed(inputs, topo, manifest)[1] == choices


@pytest.mark.parametrize("k", [16, 64])
def test_no_lut_default_on_fp8(tmp_path, k):
    with pytest.raises(ValueError, match="outside menu"):
        do_export(tmp_path/"excluded", "pair", {"gate": BASE+"_S32"}, routed=False, platform_tier="fp8")
    choices = {"gate": BASE, "up": BASE+"_S128"}
    _, _, entries = do_export(tmp_path/"dense", "pair", choices, routed=False, scale_group_k=k)
    assert entries["gate.weight"].get("scale_group_k") is None and entries["up.weight"]["scale_group_k"] == 128
    _, _, entries = do_export(tmp_path/"routed", MOE, dict.fromkeys(MEMBERS, BASE), routed=True, scale_group_k=k)
    assert "scale_group_k" not in entries[MOE]
    row = op_row(FP8, "pair", tuple(choices), [1024]*2)
    with pytest.raises(ValueError, match="default_scale_group_k"):
        OperatorScope.parse(dict(row, default_scale_group_k=k))
    cell = arm_cell("pair", D, vars(OperatorScope.parse(row)))
    assert "scale_group_k" not in cell
    for group in (32, 64, 128, 256):
        op = OperatorScope.parse(dict(row, reference_scale_group_k=[group]*2))
        assert arm_cell("pair", D, vars(op)) == dict(cell, scale_group_k=group)


@pytest.mark.parametrize("suffix,actual", [("", 128), ("_S128", None), ("_S128", 32)])
def test_catalog_rejects_wrong_group(tmp_path, suffix, actual):
    from prismaquant.pact_campaign_io import write

    fmt = BASE + suffix
    sha = write(tmp_path, "blob", b"x")["sha256"]
    record = dict(blob_bytes=1, blob_sha256=sha, source_wire_sha256=sha, rel_path="blob",
                  identity=dict(recipe={} if actual is None else dict(scale_group_k=actual)))
    costs = {"u": {fmt: dict(shape=[256,256], wire_sha256=sha)}}
    block = BlockTopology(0, "u", "u", ("u",), "input", "u", candidate_formats=((fmt,fmt),))
    info = dict(roles=[dict(tensor="u.weight", role="u", rows=256, cols=256)])
    with pytest.raises(ValueError, match="catalog scale_group_k differs"):
        wire_cells("u", info, block, (), {fmt: {"u": record}}, costs, {}, {}, directory=tmp_path)


def test_exact_multiblock_scale_budgets():
    fp8 = [(BASE+suffix, 1024 if not suffix else ScaleRung(1024, int(suffix[2:])))
           for suffix in ("_S256", "_S128", "", "_S32")]
    fp4 = [(FP4+f"_R512_S{k}", ScaleRung(512,k)) for k in (256,64,16)]
    def price(fmt, q, family, name, loss):
        n = 6 if name == MOE else 1
        resident = routed(q) if name == MOE else _dense_window_bytes(dense(family), [q])
        wire = n * byte_account(fmt, format_lane(fmt)[2], (256,256)).total_bytes
        assignment = tuple((u,fmt) for u in (sorted(MEMBERS) if n == 6 else [name]))
        lane = ((family, "routed_moe" if n == 6 else "dense"),)
        return PricedBlockOption(assignment, loss, wire, (resident,), (0,), (0,), frozenset(), (0,), lane, lane)
    menus = [[price(f,q,FP8,name,3-i) for i,(f,q) in enumerate(fp8)] for name in ("dense", MOE)]
    menus += [[price(f,q,FP4,"lut",2-i) for i,(f,q) in enumerate(fp4)], [price(BF+"_R1024",1024,BF,"bf",0)]]
    edges = tuple(EdgeFactor(0, str(i), i, i+1, {}, equivalent_zero=True) for i in range(3))
    bound = PricedExecutionPlan(tuple(map(tuple,menus)), edges, frozenset(), {}, {frozenset(): (0,)},
                                0, (0,), PlacementRule((0,)), (Fraction(1),), "mixed scales")
    minimum = sum(menu[0].resident[0] for menu in menus)
    for delta, indices in ((0, (0,0,0,0)), (640, (1,0,1,0)), (14464, (3,3,2,0))):
        cap = minimum + delta
        problem = PactV2Problem(bound, Caps(10**8, (cap,), None, 100), 1, 1)
        result = solve_pact_v2(problem, goal="optimum", limits=Limits())
        assert result.complete
        point, = result.points
        expected = dict(pair for menu,i in zip(menus,indices) for pair in menu[i].assignment)
        assert dict(point.assignment) == expected
        assert point.totals.resident_by_rank == price_assignment(bound, point.assignment).resident_by_rank == (cap,)
