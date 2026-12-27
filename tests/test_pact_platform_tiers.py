"""Hardware names and fixed and variable formats share one offline registry."""
import json
import subprocess
import sys

import pytest

from prismaquant import pact_platform_tiers as tiers
from prismaquant.activation_operators import FAMILY_ACTIVATIONS, validate_pact_rate

BF, FP8, FP4 = "PQ_BF16", "PQ_FP8", "PQ_FP4"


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
               "FP8": FP8, "FP8_E4M3": FP8, "FP4": FP4, "NVFP4": FP4, "E2M1x2": FP4,
               FP8+"_R1024_A8_DYN": FP8, FP4+"_R896_A4_DYN": FP4, FP4+"_R896_T2": FP4,
               "INT8": "PQ_INT8", "PQ_INT8_R1024": "PQ_INT8", "W8A8_INT8": "PQ_INT8"}
    for family in (BF, FP8, FP4):
        for operator in FAMILY_ACTIVATIONS[family]:
            formats[family + "_R1024@" + operator] = formats[family + "_G0_ACT_" + operator] = family
    for fmt, family in formats.items():
        assert tiers.format_family(fmt) == family
        assert tiers.tier_admits_format(name, fmt) == tiers.tier_admits_family(name, family) == (family in families)
    assert tiers.allowed_formats_for_tier(name, [*formats, *formats]) == tuple(f for f, fam in formats.items() if fam in families)


def test_tier_parser_exports_share_the_activation_owner():
    from prismaquant import activation_operators

    assert tiers.format_operator is activation_operators.format_operator
    assert tiers.format_family is activation_operators.format_family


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


def test_offline_rate_bounds():
    for family, low, high in ((BF, 256, 3584), (FP8, 256, 2048), (FP4, 128, 1024)):
        for n in (low, high):
            validate_pact_rate(family, n)
            assert tiers.tier_admits_format("blackwell", f"{family}_R{n}")
        for n in (low - 1, high + 1):
            with pytest.raises(ValueError, match="rate must be"):
                validate_pact_rate(family, n)
            with pytest.raises(ValueError, match="rate must be"):
                tiers.format_family(f"{family}_R{n}")


def test_pact_option_spelling():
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


def test_host_lookup_needs_a_discrete_gpu():
    """A host-pinned lookup frees 0 B where the GPU and host share one pool."""
    from prismaquant.activation_operators import HOST_BF16_FORMAT as HOST

    uma = "sm_121 gb10 gfx1151 rdna3.5 strix_halo strix-halo apple-silicon apple_silicon m1 m2 m3 m4 m5 metal mps".split()
    discrete = "sm_80 sm_86 sm_89 sm_90 sm_100 sm_120 ampere ada hopper gfx1100 gfx1201 gfx942 rdna3 rdna4 cdna3".split()
    assert [tiers.platform_memory_topology(f" {t.upper()} ") for t in uma + discrete] == [True] * 15 + [False] * 15
    assert {tiers.platform_memory_topology(t) for t in ("a16", "fp8", "blackwell", None, 7, "x")} == {None}
    assert tiers.format_family(HOST) == BF and tiers.tier_admits_format("blackwell", HOST)
    for target in uma:
        assert tiers.is_unified_memory_platform(target) and "unified memory" in tiers.operator_problem(target, HOST, {})
        named = target in ("strix_halo", "strix-halo", "apple_silicon", "metal", "mps")  # not a tier hardware target
        assert named or not tiers.tier_admits_format(target, HOST, {})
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


def test_device_requires_verified_operator_support():
    fmt = FP8 + "_R1024"
    supported = {(FP8, "fp8_per_token_dynamic"): ("sm_121",)}
    with pytest.raises(ValueError, match="supported_operators"):
        tiers.allowed_formats_for_tier("gb10", [fmt])
    assert tiers.allowed_formats_for_tier("gb10", [fmt], supported) == (fmt,)
    assert not tiers.tier_admits_format("hopper", fmt, supported)
    assert tiers.allowed_formats_for_tier("fp8", [fmt]) == (fmt,)
    assert tiers.format_family("E2M1") == "PQ_FP4_K1"
