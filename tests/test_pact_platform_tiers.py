"""Hardware names and fixed and variable formats share one offline registry."""
import json
import subprocess
import sys

import pytest

from prismaquant import pact_platform_tiers as tiers
from prismaquant.activation_operators import FAMILY_ACTIVATIONS, validate_pact_rate

BF, FP8, FP4 = "TESSERA_BF16_K1", "TESSERA_E4M3_K1", "TESSERA_E2M1_K2"


@pytest.mark.parametrize("name,targets,label,families", [
    ("a16", "sm_80 sm_86 ampere gfx1100 gfx1151 rdna3 rdna3.5 apple-silicon m1 m2 m3 m4", "W16A16", [BF]),
    ("fp8", "sm_89 ada sm_90 hopper gfx1201 rdna4 gfx942 cdna3 m5", "W8A8+W16A16", [BF, FP8]),
    ("blackwell", "sm_100 sm_120 sm_121 blackwell gb10", "W4A4+W8A8+W16A16", [BF, FP8, FP4]),
])
def test_registry(name, targets, label, families):
    assert tiers.TIER_ORDER == tuple(tiers.PLATFORM_TIERS) == ("a16", "fp8", "blackwell")
    tier = tiers.PLATFORM_TIERS[name]
    for raw in [name, *targets.split()]:
        assert tiers.resolve_platform_tier(f" {raw.upper()} ") == name
        assert tiers.platform_tier(raw) is tier
        assert tiers.tier_family_count(raw) == len(families)
        assert json.loads(json.dumps(tiers.tier_metadata(raw))) == dict(
            tier=name, hardware_targets=targets.split(), family_count=len(families), allowed_families=sorted(families),
            label=label, description=tier.description)
    formats = {"stock": BF, "PASSTHROUGH": BF, "BF16": BF, BF+"_R3072": BF, BF+"_R3584": BF,
               "FP8": FP8, "FP8_E4M3": FP8, "FP4": FP4, "NVFP4": FP4, "E2M1": FP4,
               FP8+"_R1024_A8_DYN": FP8, FP4+"_R896_A4_DYN": FP4, FP4+"_R896_T2": FP4,
               "INT8": "INT8", "TESSERA_INT8_K1_R1024": "INT8", "W8A8_INT8": "INT8"}
    for family in (BF, FP8, FP4):
        for operator in FAMILY_ACTIVATIONS[family]:
            formats[family + "_R1024@" + operator] = formats[family + "_G0_ACT_" + operator] = family
    for fmt, family in formats.items():
        assert tiers.format_family(fmt) == family
        assert tiers.tier_admits_format(name, fmt) == tiers.tier_admits_family(name, family) == (family in families)
    assert tiers.allowed_formats_for_tier(name, [*formats, *formats]) == tuple(f for f, fam in formats.items() if fam in families)


def test_registry_rejects_unknown_inputs():
    for target in (None, 8, "", "?", "int8", "dp4a", "w8a8_int8"):
        with pytest.raises(ValueError):
            tiers.allowed_formats_for_tier(target, [])
    for bad in (None, "", "unknown", FP8+"_Rx", FP8+"_R3_suffix", FP4+"_R1@fp8_per_token_dynamic"):
        with pytest.raises(ValueError):
            tiers.allowed_formats_for_tier("a16", [BF, bad])
        with pytest.raises(ValueError):
            tiers.tier_admits_family("gb10", bad)
    with pytest.raises(TypeError):
        tiers.PLATFORM_TIERS["x"] = tiers.platform_tier("gb10")


def test_published_tier_rate_bounds():
    from prismaquant.tessera_contract_resource import contract_resource_path
    from prismaquant.tessera_formats import family_q256_bounds, tessera_served_wire_recipe

    contract = json.loads(contract_resource_path().read_bytes())
    for family in (BF, FP8, FP4):
        entry, = (f for f in contract["formats"] if f.get("family") == family)
        low, high = entry["allowable_rungs"]["range_q256"]
        assert family_q256_bounds(family)[0] == low
        served = tessera_served_wire_recipe(family, high, structure="dense", refuse_unattested=False)
        assert family_q256_bounds(family, served)[1] >= high
        for n in (low, high):
            validate_pact_rate(family, n)
            assert tiers.tier_admits_format("blackwell", f"{family}_R{n}")
        for n in (low - 1, high + 1):
            with pytest.raises(ValueError, match="rate must be"):
                validate_pact_rate(family, n)
            with pytest.raises(ValueError, match="rate must be"):
                tiers.format_family(f"{family}_R{n}")


def test_tessera_option_spelling():
    assert tiers.tier_admits_format("fp8", FP8 + "_R1024@fp8_per_token_dynamic")
    for fmt in (BF + "_R0", BF + "_R00256", BF + "_R99999", BF + "_G00",
                FP8 + "_R1024@FP8_PER_TOKEN_DYNAMIC", FP8 + "_R1024_ACT_FP8_PER_TOKEN_DYNAMIC"):
        with pytest.raises(ValueError):
            tiers.allowed_formats_for_tier("blackwell", [fmt])


def test_registry_imports_only_stdlib(record_property):
    process = subprocess.run([sys.executable, "-S", "-c", """
import sys
from time import perf_counter_ns
start = perf_counter_ns()
import prismaquant
loaded = perf_counter_ns()
from prismaquant import pact_platform_tiers
end = perf_counter_ns()
print(loaded - start, end - loaded)
roots = {m.split('.')[0] for m in sys.modules}
assert roots <= sys.stdlib_module_names | {'prismaquant', '__main__'}, roots - sys.stdlib_module_names
assert {m for m in sys.modules if m.startswith('prismaquant.')} == {pact_platform_tiers.__name__}
"""], check=True, capture_output=True, text=True)
    package_ns, tier_ns = map(int, process.stdout.split())
    record_property("prismaquant_import_ns", package_ns)
    record_property("platform_tier_import_ns", tier_ns)


def test_host_lookup_needs_a_discrete_gpu(monkeypatch):
    """A host-pinned lookup frees 0 B where the GPU and host share one pool."""
    from prismaquant.activation_operators import HOST_BF16_FORMAT as HOST
    import tessera.resident_pricing as pricing

    uma = "sm_121 gb10 gfx1151 rdna3.5 strix_halo strix-halo apple-silicon apple_silicon m1 m2 m3 m4 m5 metal mps".split()
    discrete = "sm_80 sm_86 sm_89 sm_90 sm_100 sm_120 ampere ada hopper gfx1100 gfx1201 gfx942 rdna3 rdna4 cdna3".split()
    assert [tiers.platform_memory_topology(f" {t.upper()} ") for t in uma + discrete] == [True] * 15 + [False] * 15
    assert {tiers.platform_memory_topology(t) for t in ("a16", "fp8", "blackwell", None, 7, "x")} == {None}
    assert tiers.format_family(HOST) == BF and tiers.tier_admits_format("blackwell", HOST)
    for target in uma:
        assert tiers.is_unified_memory_platform(target) and "unified memory" in tiers.operator_problem(target, HOST)
        named = target in ("strix_halo", "strix-halo", "apple_silicon", "metal", "mps")  # not a tier hardware target
        assert named or not tiers.tier_admits_format(target, HOST)
    # Tessera C10 attests names outside this table; editions name no memory topology.
    monkeypatch.setattr(pricing, "is_unified_memory_platform", lambda name: name == "apu9", raising=False)
    assert tiers.is_unified_memory_platform("apu9") and not tiers.is_unified_memory_platform("blackwell")
    assert tiers.resolve_unified_memory(({}, {}), "blackwell", None) is None
    assert tiers.resolve_unified_memory(({},), "gb10") is True
    assert tiers.resolve_unified_memory(({"unified_memory": False}, {}), "sm_89", "blackwell") is False
    assert tiers.resolve_unified_memory(({"platform_tier": "blackwell"}, {"target_platform": "gb10"})) is True
    for docs, target in ((({"unified_memory": False},), "gb10"), (({"unified_memory": True},), "sm_89"),
                         (({"unified_memory": False},), "m4"), (({"unified_memory": True}, {"unified_memory": False}), None),
                         (({"unified_memory": False, "target_platform": "apple_silicon"},), None),
                         (({"unified_memory": False}, {"platform": "sm_121"}), None),
                         (({"unified_memory": None},), None), (({"unified_memory": 0},), None)):
        with pytest.raises(ValueError, match="unified_memory"):
            tiers.resolve_unified_memory(docs, target)


MCW1_CASES = {
    "TESSERA_MCW1_K5_R768": ((1, 5, 5, 0, 768, None), dict(kind=1, k=5, target_bpw=3.0)),
    "TESSERA_MCW1_K7_R1024": ((1, 7, 7, 0, 1024, None), dict(kind=1, k=7, target_bpw=4.0)),
    "TESSERA_MCW1_K6_NC": ((0, 6, 6, 0, None, 256), dict(kind=0, k=6, alpha=1.0)),
    "TESSERA_MCW1_K6_NC_A320": ((0, 6, 6, 0, None, 320), dict(kind=0, k=6, alpha=1.25)),
    "TESSERA_MCW1_K8_3_S100_R896": ((1, 8, 3, 100, 896, None),
                                    dict(kind=1, k_hot=8, k_cold=3, split_row=100, target_bpw=3.5)),
    "TESSERA_MCW1_K1_2_S7_NC": ((0, 1, 2, 7, None, 256), dict(kind=0, k_hot=1, k_cold=2, split_row=7, alpha=1.0)),
}
MCW1_MALFORMED = ("TESSERA_MCW1", "TESSERA_MCW1_K0_R768", "TESSERA_MCW1_K9_R768", "TESSERA_MCW1_K10_NC",
                  "TESSERA_MCW1_K7_7_S100_R1024", "TESSERA_MCW1_K7_5_S0_R1024", "TESSERA_MCW1_K07_R1024",
                  "TESSERA_MCW1_K7_R01024", "TESSERA_MCW1_K7_R0", "TESSERA_MCW1_K7_R1024@bf16_unquantized",
                  "TESSERA_MCW1_K7_R1024_S16", "TESSERA_MCW1_K7_X", "TESSERA_MCW1_K7_7_S10_NC", "TESSERA_MCW1_K7",
                  "TESSERA_MCW1_K7_5_S010_NC", "TESSERA_MCW1_K7_NC_R1024", "tessera_mcw1_k7_r1024",
                  "TESSERA_MCW1_K6_NC_A256", "TESSERA_MCW1_K6_NC_A0", "TESSERA_MCW1_K6_NC_A0320", "TESSERA_MCW1_K7_R1024_A320")


def test_mcw1_grammar_plan_entry_and_tier_admission():
    """WIRE.md v1.4: four canonical spellings with 1 <= k <= 8. Each tier gathers the weight-only BF16 body."""
    from prismaquant.activation_operators import (
        Mcw1Spec, format_mcw1_name, has_variable_resident_bytes, is_mcw1_format, mcw1_entry_format, mcw1_plan_entry,
        parse_mcw1_format,
    )

    for name, (fields, entry) in MCW1_CASES.items():
        spec = parse_mcw1_format(name)
        assert spec == Mcw1Spec(*fields) and format_mcw1_name(spec) == name and is_mcw1_format(name)
        assert spec.target_bpw == entry.get("target_bpw") and spec.alpha == entry.get("alpha")
        assert has_variable_resident_bytes(name) == (spec.kind == 1)
        assert mcw1_plan_entry(name) == dict(body="MCW1", **entry, tp_axis="column") and mcw1_entry_format(mcw1_plan_entry(name)) == name
        assert not {"grid", "q256", "passthrough", "placement"} & mcw1_plan_entry(name).keys()
        assert tiers.format_operator(name) == (BF, "bf16_unquantized") and tiers.format_family(name) == BF
        for target in ("a16", "fp8", "blackwell", "gb10", "sm_121", "m4", "gfx1201"):
            assert tiers.tier_admits_format(target, name) and tiers.operator_problem("sm_121", name) is None
    for name in MCW1_MALFORMED:
        for check in (parse_mcw1_format, tiers.format_operator, mcw1_plan_entry):
            with pytest.raises(ValueError):
                check(name)
    # Each entry must be exactly the entry of its format: no trellis field, no missing rate, no foreign k, no boolean.
    nc, k7 = mcw1_plan_entry("TESSERA_MCW1_K6_NC"), mcw1_plan_entry("TESSERA_MCW1_K7_R1024")
    for entry in (dict(nc, kind=False), dict(k7, kind=True), dict(k7, k=True), dict(k7, target_bpw=4),
                  dict(nc, alpha=1), {k: v for k, v in nc.items() if k != "alpha"}, dict(nc, alpha=0.0),
                  dict(nc, alpha=-1.0), dict(k7, alpha=1.0), dict(nc, alpha=float("inf")),
                  dict(mcw1_plan_entry("TESSERA_MCW1_K1_2_S7_NC"), split_row=True),dict(mcw1_plan_entry("TESSERA_MCW1_K5_R768"), grid="BF16"), dict(body="MCW1", kind=1, k=5, tp_axis="column"),
                  dict(body="MCW1", kind=0, k=6, target_bpw=3.0, tp_axis="column"), dict(body="MCW1", kind=0, k=9, tp_axis="column"),
                  dict(body="MCW1", kind=1, k=7, target_bpw=4.001, tp_axis="column"),
                  dict(body="MCW1", kind=0, k_hot=3, k_cold=3, split_row=4, tp_axis="column"),
                  dict(mcw1_plan_entry("TESSERA_MCW1_K6_NC"), tp_axis="row")):
        with pytest.raises(ValueError):
            mcw1_entry_format(entry)
    # The tier registry keeps its three families; the MCW1 aliases name the BF16 family.
    assert {name: tier.family_count for name, tier in tiers.PLATFORM_TIERS.items()} == dict(a16=1, fp8=2, blackwell=3)
    assert tiers.tier_admits_family("a16", "TESSERA_MCW1") and tiers.tier_admits_family("a16", "MCW1")
