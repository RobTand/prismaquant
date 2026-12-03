"""Names and scalar values for the native NVFP4 render policies."""
from __future__ import annotations

import math
import os
import struct
from collections.abc import Mapping
from typing import TYPE_CHECKING

from .format_grids import FP4_E2M1_MAX, FP8_E4M3_MAX

if TYPE_CHECKING:
    import torch

NVFP4_INPUT_GLOBAL_SCALE_SUFFIX = "input_global_scale"
UNCALIBRATED_INPUT_GLOBAL_SCALE = 1.0
LEGACY_INPUT_GLOBAL_SCALE_POLICY = (
    "legacy_6_over_calibration_amax.v1"
)
FULL_E4M3_INPUT_GLOBAL_SCALE_POLICY = (
    "full_e4m3_range_448x6_over_calibration_amax.v1"
)
MSE_GRID_INPUT_GLOBAL_SCALE_POLICY = "mse_grid_calibrated.v1"
NVFP4_INPUT_GLOBAL_SCALE_POLICIES = frozenset({
    LEGACY_INPUT_GLOBAL_SCALE_POLICY,
    FULL_E4M3_INPUT_GLOBAL_SCALE_POLICY,
    MSE_GRID_INPUT_GLOBAL_SCALE_POLICY,
})

NVFP4_SCALE_RULE_ENV = "PRISMAQUANT_NVFP4_SCALE_RULE"
NVFP4_SCALE_RULE_STATIC_6 = "static_6"
NVFP4_SCALE_RULE_FOUR_OVER_SIX_MSE = "four_over_six_mse"
NVFP4_SCALE_RULE_JOINT_MSE = "joint_mse"
_NVFP4_SCALE_RULE_ALIASES = {
    "": NVFP4_SCALE_RULE_STATIC_6,
    "default": NVFP4_SCALE_RULE_STATIC_6,
    "static": NVFP4_SCALE_RULE_STATIC_6,
    "static_6": NVFP4_SCALE_RULE_STATIC_6,
    "six": NVFP4_SCALE_RULE_STATIC_6,
    "6": NVFP4_SCALE_RULE_STATIC_6,
    "4/6": NVFP4_SCALE_RULE_FOUR_OVER_SIX_MSE,
    "4over6": NVFP4_SCALE_RULE_FOUR_OVER_SIX_MSE,
    "four_over_six": NVFP4_SCALE_RULE_FOUR_OVER_SIX_MSE,
    "four_over_six_mse": NVFP4_SCALE_RULE_FOUR_OVER_SIX_MSE,
    "mse": NVFP4_SCALE_RULE_FOUR_OVER_SIX_MSE,
    "joint": NVFP4_SCALE_RULE_JOINT_MSE,
    "joint_mse": NVFP4_SCALE_RULE_JOINT_MSE,
    "joint_scale": NVFP4_SCALE_RULE_JOINT_MSE,
    "joint_scale_opt": NVFP4_SCALE_RULE_JOINT_MSE,
    "joint_scale_optimization": NVFP4_SCALE_RULE_JOINT_MSE,
    "codebook_mse": NVFP4_SCALE_RULE_JOINT_MSE,
}


def resolve_nvfp4_scale_rule(raw: str) -> str:
    """Canonicalize the NVFP4 block-scale rule.

    ``static_6`` is the compressed-tensors/llm-compressor default: every
    16-value block maps its maximum magnitude to FP4 code ±6.  FourOverSix
    evaluates max-to-6 and max-to-4 and keeps the lower block-MSE scale while
    preserving the same NVFP4 on-disk schema and vLLM runtime kernel.
    ``joint_mse`` extends that packer-compatible candidate set to every
    positive NVFP4 codebook level, making FourOverSix a strict subset.
    """
    key = str(raw).strip().lower().replace("-", "_")
    try:
        return _NVFP4_SCALE_RULE_ALIASES[key]
    except KeyError as exc:
        allowed = ", ".join(sorted({
            NVFP4_SCALE_RULE_STATIC_6,
            NVFP4_SCALE_RULE_FOUR_OVER_SIX_MSE,
            NVFP4_SCALE_RULE_JOINT_MSE,
        }))
        raise ValueError(
            f"unsupported {NVFP4_SCALE_RULE_ENV}={raw!r}; "
            f"expected one of: {allowed}"
        ) from exc


def resolve_input_global_scale_policy(
    value: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Resolve one explicit, stampable input-global-scale policy.

    ``PRISMAQUANT_NVFP4_INPUT_GSCALE_FP8_RANGE`` remains a compatibility
    input, but it is resolved once at export startup and the resulting policy
    identity is serialized.  No runtime consumer needs to consult the env.
    """

    aliases = {
        "legacy": LEGACY_INPUT_GLOBAL_SCALE_POLICY,
        "legacy_6_over_calibration_amax": LEGACY_INPUT_GLOBAL_SCALE_POLICY,
        LEGACY_INPUT_GLOBAL_SCALE_POLICY: LEGACY_INPUT_GLOBAL_SCALE_POLICY,
        "full": FULL_E4M3_INPUT_GLOBAL_SCALE_POLICY,
        "full_e4m3": FULL_E4M3_INPUT_GLOBAL_SCALE_POLICY,
        "full_e4m3_range": FULL_E4M3_INPUT_GLOBAL_SCALE_POLICY,
        "full_e4m3_range_448x6_over_calibration_amax": (
            FULL_E4M3_INPUT_GLOBAL_SCALE_POLICY
        ),
        FULL_E4M3_INPUT_GLOBAL_SCALE_POLICY: (
            FULL_E4M3_INPUT_GLOBAL_SCALE_POLICY
        ),
        "mse": MSE_GRID_INPUT_GLOBAL_SCALE_POLICY,
        "mse_grid": MSE_GRID_INPUT_GLOBAL_SCALE_POLICY,
        "mse_grid_calibrated": MSE_GRID_INPUT_GLOBAL_SCALE_POLICY,
        MSE_GRID_INPUT_GLOBAL_SCALE_POLICY: MSE_GRID_INPUT_GLOBAL_SCALE_POLICY,
    }
    if value is None:
        env = os.environ if environ is None else environ
        value = (
            FULL_E4M3_INPUT_GLOBAL_SCALE_POLICY
            if str(env.get(
                "PRISMAQUANT_NVFP4_INPUT_GSCALE_FP8_RANGE", "0"
            )).strip() == "1"
            else LEGACY_INPUT_GLOBAL_SCALE_POLICY
        )
    canonical = aliases.get(str(value).strip().lower())
    if canonical is None:
        raise ValueError(
            f"unknown NVFP4 input-global-scale policy {value!r}; expected "
            f"one of {sorted(NVFP4_INPUT_GLOBAL_SCALE_POLICIES)}"
        )
    return canonical


def input_global_scale_from_max_abs(
    max_abs: float,
    *,
    policy: str,
    nonpositive_fallback: float | None = None,
) -> float:
    """Return a finite positive F32-representable calibrated scalar.

    ``nonpositive_fallback`` exists only for legacy compressed-tensors export,
    whose historical all-zero behavior serialized ``1.0``.  It is opt-in so a
    versioned activation contract continues to reject missing/degenerate
    calibration.  Non-finite positive values and NaNs always fail closed.
    """

    canonical = resolve_input_global_scale_policy(policy)
    if canonical == MSE_GRID_INPUT_GLOBAL_SCALE_POLICY:
        raise ValueError(
            "mse_grid_calibrated.v1 requires activation samples; call "
            "select_mse_grid_input_global_scale"
        )
    value = float(max_abs)
    if value <= 0.0 and nonpositive_fallback is not None:
        return float(input_global_scale_tensor(nonpositive_fallback).item())
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"NVFP4 activation calibration max_abs must be finite and > 0, "
            f"got {max_abs!r}"
        )
    numerator = FP4_E2M1_MAX
    if canonical == FULL_E4M3_INPUT_GLOBAL_SCALE_POLICY:
        numerator *= FP8_E4M3_MAX
    # The artifact tensor is F32.  Digest and export the rounded value, not a
    # Python-f64 value that the loader can never observe.
    result = struct.unpack("<f", struct.pack("<f", numerator / value))[0]
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(
            f"NVFP4 input_global_scale is not finite/positive after F32 "
            f"rounding: max_abs={value}, policy={canonical}, value={result}"
        )
    return result


def input_global_scale_tensor(value: float) -> torch.Tensor:
    """Canonical compressed-tensors scalar representation: F32 shape ``[1]``."""

    rounded = struct.unpack("<f", struct.pack("<f", float(value)))[0]
    if not math.isfinite(rounded) or rounded <= 0.0:
        raise ValueError(
            f"input_global_scale must be finite and > 0, got {value!r}"
        )
    import torch
    return torch.tensor([rounded], dtype=torch.float32)


def resolve_input_global_scale_value(
    override: float | None = None,
    *,
    target: str | None = None,
    calibrated_scales: Mapping[str, float] | None = None,
    allow_uncalibrated_fallback: bool = False,
) -> float:
    """Resolve explicit override -> calibrated mapping -> legacy fallback.

    The fallback is deliberately disabled by default.  Calling with
    ``allow_uncalibrated_fallback=True`` preserves old native-export bytes but
    also means the result cannot attest the versioned fused-W4A4 contract.
    """

    value = override
    if value is None and target is not None and calibrated_scales:
        value = calibrated_scales.get(str(target))
    if value is None:
        if not allow_uncalibrated_fallback:
            raise ValueError(
                "NVFP4 activation contract has no calibrated "
                f"{NVFP4_INPUT_GLOBAL_SCALE_SUFFIX}"
                + (f" for {target!r}" if target is not None else "")
            )
        value = UNCALIBRATED_INPUT_GLOBAL_SCALE
    # Preserve legacy override/map semantics.  Artifact construction performs
    # the existing F32 cast; strict contract paths use input_global_scale_tensor
    # when they build and digest their physical mapping.
    return float(value)
