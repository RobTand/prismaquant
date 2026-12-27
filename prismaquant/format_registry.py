"""Quantization format metadata and deferred reference quantizers.

Register formats with register_format(). FormatSpec defines byte accounting,
the AutoRound configuration, the reference quantizers, and hardware limits.
"""
from __future__ import annotations

from .stock_formats import (
    Callable, FORMAT_ALIASES, FormatSpec, Fraction, Iterable, NVFP4_SERVED_ACTIVATION_CONTRACT,
    REGISTRY, RETIRED_CODEBOOK_ARCHIVE, RetiredFormatError, StaticActivationContract,
    W8A16_COMPAT_FORMAT_NAMES, ZERO_COST_FORMATS, __annotations__, _FP8_EXPORTS, _LAZY_NAMES,
    _MX_EXPORTS, _build_codebooks, _cache, _codebook_on_device, _e2m1_codebook, _fp_values,
    _gguf_autoround, _int_autoround, _make_gguf_spec, _make_plain_fp8_activation_vllm_rtn,
    _make_plain_fp8_weight_rtn, _make_rtn, _modules, _mx_autoround, _mx_rounded_amax_power2,
    _mxfp8_e4m3_activation_vllm_rtn, _mxfp8_e4m3_weight_rtn, _mxfp8_ue8m0_activation_rtn,
    _mxfp8_ue8m0_weight_rtn, _nv_autoround, _nvfp4_export_aligned_rtn, _os,
    _plain_fp8_autoround, _qdq_accepts_col_weights, _rtn_uniform_int, _snap_scale_e8m0,
    act_bits_quantize_input, canonical_stock_format_name,
    cpu_e2m1_codebook, dataclass,
    field, math, refuse_retired_codebook_format, register_format, registry_rtn_levers,
    weighted_quantize_dequantize,
)

_registry = _modules[__name__]


def _share_stock_bindings():
    from . import stock_formats

    # Rebinding a legacy export must also reach functions defined in stock_formats.
    shared = {name for name in vars(stock_formats).keys() & globals().keys()
              if not name.startswith("__") and name != "_registry"} | _LAZY_NAMES

    class RegistryModule(type(stock_formats)):
        def __setattr__(self, name, value):
            if name in shared:
                setattr(stock_formats, name, value)
            super().__setattr__(name, value)

        def __delattr__(self, name):
            if name in shared:
                delattr(stock_formats, name)
            super().__delattr__(name)

    _registry.__class__ = RegistryModule


_share_stock_bindings()
del _share_stock_bindings


def __getattr__(name):
    if name in _LAZY_NAMES:
        from . import stock_formats
        return globals().setdefault(name, getattr(stock_formats, name))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(globals().keys() | _LAZY_NAMES)


def normalize_format_input(fmt: object) -> str:
    """Uppercase a name and preserve the case of a lane's activation operator."""
    raw = str(fmt).strip()
    base, sep, operator = raw.partition("@")
    if sep and (base.upper().startswith("PQ_") or format_family_of(base.upper()) is not None):
        return f"{base.upper()}{sep}{operator}"
    return raw.upper()


def canonical_format_name(name: str) -> str:
    """Resolve stock aliases and normalize the base of a parameterized format."""
    resolved = canonical_stock_format_name(name)
    if resolved in REGISTRY or resolved in FORMAT_ALIASES:
        return resolved
    base, sep, operator = resolved.partition("@")
    upper_base = base.upper()
    if upper_base.startswith("PQ_") or format_family_of(upper_base) is not None:
        return f"{upper_base}{sep}{operator}"
    return resolved


def aliases_for(name: str) -> tuple[str, ...]:
    canonical = canonical_format_name(name)
    aliases = [alias for alias, target in FORMAT_ALIASES.items()
               if target == canonical]
    return (canonical, *aliases)


def list_formats(family: str | None = None) -> list[FormatSpec]:
    if family is None:
        return sorted(REGISTRY.values(), key=lambda s: s.effective_bits)
    return sorted((s for s in REGISTRY.values() if s.family == family),
                  key=lambda s: s.effective_bits)


def list_producer_formats(family: str | None = None) -> list[FormatSpec]:
    """Return formats legal in newly produced menus and assignments.

    ``list_formats`` intentionally remains the compatibility inventory used by
    readers and historical reports.  Producer code must opt into this narrower
    API so accepting an old wire id cannot silently make it allocatable again.
    """

    return [
        spec for spec in list_formats(family)
        if spec.producer_eligible
    ]


def format_is_producer_eligible(name: str, *, context_by_unit=None) -> bool:
    """Check producer eligibility for a stock row or a synthesized format.

    A shared menu can include a format that at least one unit admits.
    Each candidate must still pass the check for its own unit.
    """
    canonical = canonical_format_name(name)
    family = format_family_of(canonical) if context_by_unit is not None else None
    if family is not None:
        # A shared allocator menu is the union of its units' admissible rungs,
        # not a model-wide attestation. build_candidates still tests EACH
        # unit against its own context. Never install this transient answer
        # in the registry or in a context-free synthesized FormatSpec.
        from .lane_spec import family_hook
        unique = {context.key(): context for context in context_by_unit.values()
                  if context is not None}
        return family_hook(family, "format_admitted_in_contexts")(
            canonical, tuple(unique.values()))
    try:
        spec = get_format(canonical)
    except KeyError:
        return False
    if spec is None or not spec.producer_eligible:
        return False
    return True


_UNSET_CONTAINER = object()


def output_head_formats(model_path, profile, *, export_container=_UNSET_CONTAINER, serving_scope=None,
                        assignment=None, requested_formats=()):
    """Resolve the head menu for a cache or validator reading an assignment."""
    if serving_scope is not None:
        if export_container not in (_UNSET_CONTAINER, "pqx"):
            raise ValueError("export_container conflicts with serving_scope")
        export_container = "pqx"
    if export_container in ("gguf", "pqx"):
        return frozenset()
    from .output_head import native_output_head_formats

    return native_output_head_formats(model_path, profile)


def require_producer_formats(
    names: Iterable[str],
    *,
    where: str = "producer format menu",
    context_by_unit=None,
) -> list[FormatSpec]:
    """Resolve a new-artifact menu without admitting reader-only wire ids.

    Explicit serving contexts admit the union needed by a per-unit allocator.
    Returned specs remain context-free byte descriptions; scoped serving
    claims belong to the individual candidates, not a global spec mutation.
    """

    requested = [str(name) for name in names]
    if context_by_unit is not None:
        # Every rate asks the same scope union. Reduce the model-sized input
        # once, while leaving the caller's per-unit evidence untouched.
        context_by_unit = {context.key(): context for context in context_by_unit.values()
                           if context is not None}
    nonproducer = [
        name for name in requested
        if not format_is_producer_eligible(name, **(
            {"context_by_unit": context_by_unit} if context_by_unit is not None else {}))
    ]
    if nonproducer:
        raise ValueError(
            f"{where} may contain only producer-eligible formats; "
            f"reader-only/unsupported entries: {nonproducer}"
        )
    return [get_format(name) for name in requested]


def format_family_of(name: object):
    """The lane format family that owns ``name``, **without importing it**.

    Consumers ask only "whose format is this?" before deciding whether to
    take a lane's path: ``render_production_weight`` and the
    production-cache miss fallbacks in ``perturbed_x_cache`` and
    ``aura_cost``. These are on the hot path of every stock format too,
    so the question must not drag in the answer's dependencies -- a lane's
    code can require a package an NVFP4-only pipeline does not have.

    So this is the family's own name prefix, declared as data in the lane spec
    (``lane_specs/*.json`` ``format_families``), and it is deliberately a
    *prefix* test rather than a parse: a family-shaped name naming an illegal
    member is still the family's to refuse, with its own error, not the
    registry's KeyError about an unknown format. Returns a
    ``lane_declarations.LaneFormatFamily`` or ``None`` for a registry format.
    """
    from .lane_declarations import format_family_for_name

    return format_family_for_name(name)


def requires_production_render(name: object) -> bool:
    """Must ``name`` be rendered by the production cache, never by RTN?

    Answered for a bare name from the owning family's declaration, so a
    cache-miss fallback can refuse before it resolves (and synthesizes) the
    spec. A registry row answers with its own ``FormatSpec`` field.
    """
    family = format_family_of(name)
    if family is not None:
        return family.requires_production_render
    if isinstance(name, str) and name.upper().startswith("PQ_"):
        return True
    spec = REGISTRY.get(canonical_format_name(str(name))) if isinstance(name, str) else None
    return bool(spec is not None and spec.requires_production_render)


def format_owner_label(name: object) -> str:
    """The display label of the family that owns ``name``, for refusals."""
    family = format_family_of(name)
    return family.label if family is not None else str(name)


def rate_axis_format(name: object) -> bool:
    """Is ``name`` a rung on a lane family's continuous rate axis?"""
    family = format_family_of(name)
    return family is not None and family.rate_axis


# -- a family's name grammar, answered by its lane (decoupling step 6) ------
#
# The allocator and its DP ask four questions about a format NAME that only
# the name's family can answer: what a serving unit's members must share
# (the promotion class), whether a name is a whole-group option, what one
# fused module commits to, and which member and rung a name spells. A registry
# format answers each without a lane: it is its own class, never a group
# option, commits to nothing a licence names, and parses to no rung. A family
# answers through its lane plugin, looked up when asked, so a test that
# substitutes the lane's function still reaches every caller.

def promotion_class_for(fmt: object) -> str:
    """The identity every member of one serving unit must share.

    A registry format is its own class. A family rung answers with the part
    of its name that selects the decoder. Members can have different rates.
    """
    if not isinstance(fmt, str):
        return str(fmt)
    family = format_family_of(fmt)
    if family is None:
        return fmt
    from .lane_spec import family_hook

    return family_hook(family, "promotion_class")(fmt)


def is_whole_group_option(fmt: object) -> bool:
    """Is ``fmt`` a whole-group option (a rung per member), not one format?"""
    family = format_family_of(fmt)
    if family is None:
        return False
    from .lane_spec import family_hook

    return bool(family_hook(family, "is_group_option")(fmt))


def whole_group_option_namer(promotion_class: str):
    """``index -> name`` of one promotion class's whole-group options: one lane lookup per fold."""
    family = format_family_of(promotion_class)
    if family is None:
        raise ValueError(
            f"{promotion_class!r} is a registry format; only a lane family's "
            "promotion class has whole-group options")
    from .lane_spec import family_hook

    return family_hook(family, "group_option_namer")(promotion_class)


def whole_group_option_name(promotion_class: str, index: int) -> str:
    """The name of the ``index``-th whole-group option of one promotion class."""
    return whole_group_option_namer(promotion_class)(index)


def fused_signature_for(fmt: object, shared_fields, *, structure=None):
    """What ``fmt`` commits one fused module to over ``shared_fields``.

    ``None`` for a name no family claims: the question does not apply.
    """
    family = format_family_of(fmt)
    if family is None:
        return None
    from .lane_spec import family_hook

    return family_hook(family, "fused_signature")(fmt, shared_fields, structure=structure)


def parse_family_rung(fmt: object):
    """``(member, rung)`` for a family rung name, or ``None``.

    ``None`` for a registry format and for a family name that is not a rung.
    A family-shaped name that spells an illegal rung raises the family's own
    ``ValueError``: silence there would put an unpriced format in front of
    the DP.
    """
    if isinstance(fmt, str) and fmt.startswith("PQ_"):
        from .activation_operators import FAMILY_ACTIVATIONS, base_rate_format, candidate_format, format_operator

        if fmt in FAMILY_ACTIVATIONS or fmt == "PQ_INT8":
            return None
        family_name, _ = format_operator(fmt)
        base = base_rate_format(fmt)
        prefix, sep, rate = base.rpartition("_R")
        if not sep or prefix != family_name or not rate.isdecimal():
            raise ValueError(f"expected a PACT rate format, got {fmt!r}")
        candidate_format(fmt)
        return (family_name, int(rate))
    family = format_family_of(fmt)
    if family is None:
        return None
    from .lane_spec import family_hook

    return family_hook(family, "parse_format_name")(fmt)


def _require_pact_render(weight):
    raise ValueError("PACT rate formats require a measured production weight render")


def _pact_rate_spec(canonical: str) -> FormatSpec:
    """Describe a measured PACT rate without granting producer eligibility."""
    from dataclasses import replace
    import re

    from .activation_operators import (
        FP8_T2, NVFP4_T2, candidate_activation, candidate_format, candidate_scale_group_k,
    )

    # K1 has a static activation quantizer but no PACT search interval.
    if match := re.fullmatch(r"PQ_FP4_K1_R([1-9][0-9]*)", canonical):
        family, rate = "PQ_FP4_K1", int(match[1])
    else:
        rung = parse_family_rung(canonical)
        if rung is None:
            raise ValueError(f"expected a PACT rate format, got {canonical!r}")
        family, rate = rung
    canonical = candidate_format(canonical)
    bpp = Fraction(rate, 256)
    source = REGISTRY[{"PQ_BF16": "BF16", "PQ_FP8": "FP8_E4M3", "PQ_FP4": "NVFP4",
                       "PQ_FP4_K1": "NVFP4", "PQ_INT8": "INT8_W8A16"}[family]]
    selected = candidate_activation(canonical)
    quantizer = source.activation_quantize_dequantize
    static = source.static_activation_contract
    if selected is not None:
        from .exact_activation_contract import fp8_two_term_qdq
        from .nvfp4_activation_contract import nvfp4_two_term_qdq

        quantizer = {FP8_T2: fp8_two_term_qdq, NVFP4_T2: nvfp4_two_term_qdq}[selected]
        static = None
    elif static is not None:
        static = replace(static, measured_as_served=True)
    # The rate includes scales. Only the activation path uses the stock operator.
    return FormatSpec(
        name=canonical, family=family, weight_bits=float(bpp), exact_bits_per_param=bpp,
        group_size=candidate_scale_group_k(canonical) or source.group_size,
        scale_bits=0, scale_dtype_name="none", weight_element_dtype=source.weight_element_dtype,
        act_bits=source.act_bits or 16, act_dtype_name=source.act_dtype_name or "bfloat16",
        act_group_size=source.act_group_size or 0, min_capability_sm=source.min_capability_sm,
        activation_contract=selected, activation_quantize_dequantize=quantizer,
        static_activation_contract=static, quantize_dequantize=_require_pact_render,
        requires_production_render=True, producer_eligible=False,
    )


def get_format(name: str, *, structure: str | None = None) -> FormatSpec:
    canonical = canonical_format_name(name)
    if canonical not in REGISTRY:
        if canonical.startswith("PQ_"):
            return _pact_rate_spec(canonical)
        family = format_family_of(canonical)
        if family is not None:
            from .lane_spec import family_hook

            spec = family_hook(family, "synthesize_format")(canonical, structure=structure)
            if spec is not None:
                return spec
        if canonical == "FP8_E4M3_BLOCK":
            from .pqx_native_encode import synthesize_pqx_native_format

            spec = synthesize_pqx_native_format(canonical)
            if spec is not None:
                return spec
        from .stock_formats import _refuse_unknown_format
        _refuse_unknown_format(name, canonical)
    return REGISTRY[canonical]


__all__ = [name for name in __dir__() if not name.startswith("_")]
