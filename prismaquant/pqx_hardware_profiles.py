"""Hardware-aware PACT v2 target profiles for universal mixed-format ``pqx-1.0`` planning.

Models 7 deployment hardware profiles across 6 silicon architectures (Blackwell UMA & discrete,
Ampere, Ada, RDNA 4, RDNA 3.5, Apple Metal) without hardcoded hostnames, respecting:
- Memory topology (UMA vs discrete VRAM + separate host RAM: host spill is forbidden on UMA),
- Real memory bandwidth (GB/s) and compute throughput (TFLOPS) for FP16/BF16, FP8, and FP4,
- Native hardware tensor-core prefill dispatch vs zero-spill W4A16/W8A16 fused GEMV decode and
  dequant-to-FP16 BLAS prefill,
- Hardware-maximal PACT v2 candidate menus combining UTQ1 (2.0-8.0 bpw) + native 4/8-bit + BF16.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .exl3_spec import NATIVE_LEAF_FORMATS, native_linear_bytes
from .utq_spec import is_utq_format_name, parse_utq_format_name, utq_linear_bytes


@dataclass(frozen=True)
class PqxHardwareProfile:
    """One deployment silicon target for PACT v2 mixed-format ``pqx-1.0`` allocation."""
    name: str
    arch: str
    backend: str  # "cuda" | "rocm" | "metal"
    label: str
    is_uma: bool
    memory_bandwidth_gb_s: float
    fp16_tflops: float
    fp8_tflops: float  # 0.0 when silicon has no native FP8 tensor cores
    fp4_tflops: float  # 0.0 when silicon has no native FP4 tensor cores
    has_hw_fp4: bool
    has_hw_mxfp4: bool
    has_hw_fp8: bool
    decode_m_threshold: int
    hw_fp8_m_threshold: int
    hw_fp4_m_threshold: int
    recommended_native_formats: tuple[str, ...]
    aliases: tuple[str, ...] = ()

    @property
    def host_spill_allowed(self) -> bool:
        """Discrete VRAM GPUs may use pinned Host RAM as a Tier-1 cache/spill pool; UMA shares one pool."""
        return not self.is_uma


_PROFILES = (
    PqxHardwareProfile(
        name="gb10",
        arch="sm_121a",
        backend="cuda",
        label="NVIDIA GB10 / DGX Spark (Blackwell sm_121a UMA)",
        is_uma=True,
        memory_bandwidth_gb_s=273.0,
        fp16_tflops=100.0,
        fp8_tflops=200.0,
        fp4_tflops=400.0,
        has_hw_fp4=True,
        has_hw_mxfp4=False,
        has_hw_fp8=True,
        decode_m_threshold=8,
        hw_fp8_m_threshold=32,
        hw_fp4_m_threshold=64,
        recommended_native_formats=("NVFP4", "MXFP4", "FP8_E4M3", "FP8_E4M3_BLOCK", "MXFP8_E4M3", "BF16"),
        aliases=("sm_121a", "sm_121", "spark", "dgx_spark", "blackwell_uma"),
    ),
    PqxHardwareProfile(
        name="blackwell_sm120",
        arch="sm_120",
        backend="cuda",
        label="NVIDIA Blackwell Discrete (sm_120 Discrete VRAM)",
        is_uma=False,
        memory_bandwidth_gb_s=1792.0,
        fp16_tflops=419.0,
        fp8_tflops=838.0,
        fp4_tflops=1676.0,
        has_hw_fp4=True,
        has_hw_mxfp4=True,
        has_hw_fp8=True,
        decode_m_threshold=8,
        hw_fp8_m_threshold=32,
        hw_fp4_m_threshold=64,
        recommended_native_formats=("NVFP4", "MXFP4", "FP8_E4M3", "FP8_E4M3_BLOCK", "MXFP8_E4M3", "BF16"),
        aliases=("sm_120", "rtx5090", "rtx5080", "blackwell_discrete"),
    ),
    PqxHardwareProfile(
        name="rtx3080_sm86",
        arch="sm_86",
        backend="cuda",
        label="NVIDIA Ampere RTX 3080 (sm_86 Discrete VRAM)",
        is_uma=False,
        memory_bandwidth_gb_s=760.0,
        fp16_tflops=119.0,
        fp8_tflops=0.0,
        fp4_tflops=0.0,
        has_hw_fp4=False,
        has_hw_mxfp4=False,
        has_hw_fp8=False,
        decode_m_threshold=8,
        hw_fp8_m_threshold=0,
        hw_fp4_m_threshold=0,
        recommended_native_formats=("NVFP4", "MXFP4", "FP8_E4M3", "FP8_E4M3_BLOCK", "MXFP8_E4M3", "BF16"),
        aliases=("sm_86", "sm_80", "ampere", "rtx3080", "rtx3090"),
    ),
    PqxHardwareProfile(
        name="ada_sm89",
        arch="sm_89",
        backend="cuda",
        label="NVIDIA Ada Lovelace (sm_89 Discrete VRAM)",
        is_uma=False,
        memory_bandwidth_gb_s=1008.0,
        fp16_tflops=165.0,
        fp8_tflops=330.0,
        fp4_tflops=0.0,
        has_hw_fp4=False,
        has_hw_mxfp4=False,
        has_hw_fp8=True,
        decode_m_threshold=8,
        hw_fp8_m_threshold=32,
        hw_fp4_m_threshold=0,
        recommended_native_formats=("FP8_E4M3", "FP8_E4M3_BLOCK", "NVFP4", "MXFP4", "MXFP8_E4M3", "BF16"),
        aliases=("sm_89", "ada", "rtx4070", "rtx4090", "l40s"),
    ),
    PqxHardwareProfile(
        name="rx9070xt_gfx1201",
        arch="gfx1201",
        backend="rocm",
        label="AMD Radeon RX 9070 XT (RDNA 4 gfx1201 Discrete VRAM)",
        is_uma=False,
        memory_bandwidth_gb_s=640.0,
        fp16_tflops=97.0,
        fp8_tflops=194.0,
        fp4_tflops=0.0,
        has_hw_fp4=False,
        has_hw_mxfp4=False,
        has_hw_fp8=True,
        decode_m_threshold=8,
        hw_fp8_m_threshold=32,
        hw_fp4_m_threshold=0,
        recommended_native_formats=("FP8_E4M3", "FP8_E4M3_BLOCK", "NVFP4", "MXFP4", "MXFP8_E4M3", "BF16"),
        aliases=("gfx1201", "rdna4", "rx9070xt"),
    ),
    PqxHardwareProfile(
        name="strix_halo_gfx1151",
        arch="gfx1151",
        backend="rocm",
        label="AMD Strix Halo APU (RDNA 3.5 gfx1151 UMA)",
        is_uma=True,
        memory_bandwidth_gb_s=256.0,
        fp16_tflops=59.0,
        fp8_tflops=0.0,
        fp4_tflops=0.0,
        has_hw_fp4=False,
        has_hw_mxfp4=False,
        has_hw_fp8=False,
        decode_m_threshold=8,
        hw_fp8_m_threshold=0,
        hw_fp4_m_threshold=0,
        recommended_native_formats=("NVFP4", "MXFP4", "FP8_E4M3", "FP8_E4M3_BLOCK", "MXFP8_E4M3", "BF16"),
        aliases=("gfx1151", "rdna3.5", "strix_halo", "strix-halo"),
    ),
    PqxHardwareProfile(
        name="apple_m5_metal",
        arch="apple_metal",
        backend="metal",
        label="Apple Silicon M5 (Metal UMA)",
        is_uma=True,
        memory_bandwidth_gb_s=153.6,
        fp16_tflops=32.0,
        fp8_tflops=0.0,
        fp4_tflops=0.0,
        has_hw_fp4=False,
        has_hw_mxfp4=False,
        has_hw_fp8=False,
        decode_m_threshold=8,
        hw_fp8_m_threshold=0,
        hw_fp4_m_threshold=0,
        recommended_native_formats=("NVFP4", "MXFP4", "FP8_E4M3", "FP8_E4M3_BLOCK", "MXFP8_E4M3", "BF16"),
        aliases=("apple_metal", "apple-silicon", "apple_silicon", "m5", "metal", "mps"),
    ),
)

PQX_HARDWARE_PROFILES: Mapping[str, PqxHardwareProfile] = MappingProxyType({p.name: p for p in _PROFILES})
_ALIAS_TO_PROFILE: Mapping[str, str] = MappingProxyType(
    {alias.lower(): p.name for p in _PROFILES for alias in (p.name, p.arch, *p.aliases)}
)


def resolve_pqx_hardware_profile(target: str | PqxHardwareProfile) -> PqxHardwareProfile:
    """Resolve a canonical profile name, arch, or alias to its ``PqxHardwareProfile``."""
    if isinstance(target, PqxHardwareProfile):
        return target
    if isinstance(target, str):
        key = target.strip().lower()
        if key in _ALIAS_TO_PROFILE:
            return PQX_HARDWARE_PROFILES[_ALIAS_TO_PROFILE[key]]
    raise ValueError(f"unknown PQX hardware profile {target!r}")


def pqx_dispatch_regime(target: str | PqxHardwareProfile, fmt: str, batch_tokens: int) -> str:
    """Select the hardware-maximal dispatch regime for ``fmt`` at token count ``M = batch_tokens``.

    Returns one of: ``"bf16_blas"``, ``"utq1_gemv"``, ``"utq1_prefill"``, ``"native_gemv"``,
    ``"hw_fp4"``, ``"hw_fp8"``, ``"dequant_blas"``.
    """
    if type(batch_tokens) is not int or batch_tokens <= 0:
        raise ValueError(f"batch_tokens must be a positive int, got {batch_tokens!r}")
    p = resolve_pqx_hardware_profile(target)
    if fmt == "BF16":
        return "bf16_blas"
    if is_utq_format_name(fmt):
        return "utq1_gemv" if batch_tokens <= p.decode_m_threshold else "utq1_prefill"
    if fmt not in NATIVE_LEAF_FORMATS:
        raise ValueError(f"unsupported PQX format {fmt!r}")
    if batch_tokens <= p.decode_m_threshold:
        return "native_gemv"
    if fmt == "NVFP4":
        if p.has_hw_fp4 and batch_tokens >= p.hw_fp4_m_threshold:
            return "hw_fp4"
        return "dequant_blas"
    if fmt == "MXFP4":
        if p.has_hw_mxfp4 and batch_tokens >= p.hw_fp4_m_threshold:
            return "hw_fp4"
        return "dequant_blas"
    if fmt == "FP8_E4M3":
        if p.has_hw_fp8 and batch_tokens >= p.hw_fp8_m_threshold:
            return "hw_fp8"
        return "dequant_blas"
    if fmt in ("FP8_E4M3_BLOCK", "MXFP8_E4M3"):
        # P1-1: WS-16 native_fp hw_fp8_gemm_into supports fp8_e4m3_channel only;
        # block-128 FP8 and MXFP8 route prefill to W8A16 dequant_blas.
        return "dequant_blas"
    return "dequant_blas"


def pqx_candidate_menu(
    target: str | PqxHardwareProfile,
    *,
    utq1_rates: tuple[int | float, ...] = (2, 2.5, 3, 3.5, 4, 4.5, 5, 6),
    include_bf16: bool = True,
    include_mx: bool = True,
    include_fp8_block: bool = True,
) -> tuple[str, ...]:
    """Build a hardware-aware PACT v2 candidate menu combining UTQ1 + native 4/8-bit + BF16."""
    from .utq_spec import format_utq_name

    p = resolve_pqx_hardware_profile(target)
    menu = [format_utq_name(r) for r in utq1_rates]
    for fmt in p.recommended_native_formats:
        if fmt == "BF16" and not include_bf16:
            continue
        if fmt in ("MXFP4", "MXFP8_E4M3") and not include_mx:
            continue
        if fmt == "FP8_E4M3_BLOCK" and not include_fp8_block:
            continue
        if fmt not in menu:
            menu.append(fmt)
    return tuple(menu)


def estimate_pqx_linear_ms(
    target: str | PqxHardwareProfile,
    fmt: str,
    in_features: int,
    out_features: int,
    batch_tokens: int,
) -> float:
    """Analytical roofline latency estimate (ms) for one PQX linear projection on ``target``.

    Uses exact wire bytes for memory-bandwidth time and hardware-matched tensor-core throughput
    (FP4 TC on Blackwell, FP8 TC on Blackwell/Ada/RDNA4, FP16/BF16 TC on Ampere/RDNA3.5/Metal)
    for compute time.
    """
    p = resolve_pqx_hardware_profile(target)
    regime = pqx_dispatch_regime(p, fmt, batch_tokens)
    if is_utq_format_name(fmt):
        weight_bytes = utq_linear_bytes(in_features, out_features, parse_utq_format_name(fmt)).resident_bytes
    else:
        weight_bytes = native_linear_bytes(fmt, in_features, out_features).resident_bytes
    act_bytes = 2 * batch_tokens * (in_features + out_features)
    mem_ms = ((weight_bytes + act_bytes) / (p.memory_bandwidth_gb_s * 1e9)) * 1e3

    flops = 2.0 * batch_tokens * in_features * out_features
    if regime == "hw_fp4" and p.fp4_tflops > 0:
        tflops = p.fp4_tflops
    elif regime == "hw_fp8" and p.fp8_tflops > 0:
        tflops = p.fp8_tflops
    else:
        tflops = p.fp16_tflops
    compute_ms = (flops / (tflops * 1e12)) * 1e3

    # Dequant-to-FP16 BLAS prefill adds one tile-buffered weight-staging pass over the dequantized tiles
    # (on-chip/L2 streaming penalty ~15% of FP16 GEMM compute or weight-read time).
    if regime == "dequant_blas":
        compute_ms *= 1.15
    elif regime == "utq1_prefill":
        compute_ms *= 1.10
    return max(mem_ms, compute_ms)
