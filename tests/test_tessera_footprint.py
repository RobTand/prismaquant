"""Bytes for a Tessera Linear, and the allocator pricing that rests on them.

The property under test is that PrismaQuant's byte budget, Tessera's exact-byte
accountant and the artifact an exporter would write are **one number**.  So the
tests here check the pricing against the published ladder rather than against
themselves, and check that the whole grid-space prices at the bounds the family
descriptor advertises -- a family that claims [1.00, 4.00] bpp and prices at
[1.50, 7.50] is not a family, it is two disagreeing statements.

Every "the rung is not a rate" assertion in this file was written on
2026-09-01 against a serialiser that wrote the COMPLETION plane at full width
whatever depth the encoder spent, and every one of them is inverted below.
The rung *is* a rate; the flat ladder was a bug in three places (tessera
`a96064b`, `eec18ba`).
"""
from copy import deepcopy
from fractions import Fraction
from functools import cache

import pytest

from prismaquant import tessera_footprint, tessera_formats
from prismaquant.tessera_allocator import build_tessera_allocator_candidate
from prismaquant.tessera_footprint import (
    TESSERA_TENSOR_PAYLOAD_SCHEMA,
    tessera_tensor_payload_breakdown,
    validate_tessera_tensor_payload_breakdown,
)
from prismaquant.tessera_formats import (
    Q256_UNIT,
    TesseraFormatError,
    artifact_bpp,
    enumerate_grid_space,
    family_q256_bounds,
    family_rate_cap,
    get_tessera_family,
    realisable_rungs,
    recipe_from_wire_names,
    scale_plane_name,
    tessera_wire_recipe,
)
from tessera import layout as tessera_layout
from tessera.grammar import forest_plane_bytes
from tessera.manifest import BodyKind

SHAPE = (4096, 4096)


@pytest.fixture(scope="module", autouse=True)
def reuse_scalar_grids():
    """Build each immutable scalar grid once across arities."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tessera_formats, "lloyd_max_grid", cache(tessera_formats.lloyd_max_grid))
        yield


def _side_bpp(out, shape=None):
    """What the container side bytes cost per position (#1609).

    The published ladders and ``artifact_bpp`` are plane-region figures; the
    price also carries the frame, manifest and member name, which the breakdown
    reports as ``container_side_bytes``.  Tests peel that term off with the
    breakdown's own figure rather than restating a width: the measurement of
    the term against Tessera's writer lives in the container side-byte tests below.
    """
    rows, columns = shape or SHAPE
    return Fraction(int(out["container_side_bytes"]) * 8, rows * columns)


def _forest_bpp(family, rung, shape, wire=None):
    """What a TCQ unit's forest costs per position at ``shape``.

    The ALPHABET and DESCENDANT planes, one anchor table and one descendant
    table per *distinct* rate in the schedule, written per unit
    (``tessera.unit_artifact._forest_planes``).  The published ladders below
    are **position-domain** figures -- body plus scale plane, the quantity they
    were derived as -- so they are compared against the artifact's rate minus
    this rather than restated; the size comes from Tessera's own
    ``forest_plane_bytes`` and never from a formula written here (#126).
    """
    spec = get_tessera_family(family)
    wire = tessera_wire_recipe(spec, rung) if wire is None else wire
    if BodyKind(wire.body) is not BodyKind.TCQ:
        return Fraction(0)
    rates = spec.column_schedule(rung, shape[1], recipe=wire)
    return Fraction(
        sum(forest_plane_bytes(rates, family_rate_cap(spec, wire))) * 8,
        shape[0] * shape[1],
    )

# (family, body q256, published artifact bpp) -- published on the span-1 S6b
# wire (tessera schema minor 0), which is therefore named explicitly below: a
# published figure is a property of the wire it was measured on.
MEASURED = [
    ("TESSERA_E2M1_K1", 768, 3.5),
    ("TESSERA_E2M1_K2", 896, 4.0),
    ("TESSERA_LM16_K2", 896, 4.0),
    ("TESSERA_LM16_K1", 768, 3.5),
    # Sub-cap rungs, published as 4.5 and 5.5 and worth exactly that.  They
    # were briefly "corrected" to 7.5 when the serialiser was found writing
    # COMPLETION at full width whatever depth the encoder spent; that was a
    # bug's arithmetic, fixed in tessera `a96064b`.
    ("TESSERA_E4M3_K1", 1024, 4.5),
    ("TESSERA_E4M3_K1", 1280, 5.5),
]

# The same rungs under the exporter's default wire, which is a function of the
# grid AND the rung since 2026-09-02.  On the span-2 coset trellis over LUT16
# the stored labels cost exactly what the plane saves at arity 2, so K2 R896
# stays 4.0, while at arity 1 they cost a quarter-bit more and K1 rungs weigh
# +0.25.  E4M3 left that wire entirely: the window body over the CHANNEL plane
# pays no labels and no block plane, and instead pays two *per-unit* terms --
# one fp16 per output row and a 2^14-byte table -- which at this 4096x4096
# shape come to 16/4096 + 2^14*8/4096^2 = 0.01171875 bpp.
DEFAULT_WIRE = [
    ("TESSERA_E2M1_K1", 768, 3.75),
    ("TESSERA_E2M1_K2", 896, 4.0),
    ("TESSERA_LM16_K2", 896, 4.0),
    ("TESSERA_LM16_K1", 768, 3.75),
    ("TESSERA_E4M3_K1", 1024, 4.01171875),
    ("TESSERA_E4M3_K1", 1280, 5.01171875),
]


@pytest.mark.parametrize("family,q256,bpp", MEASURED)
def test_the_measured_ladder_prices_at_its_published_bpp(family, q256, bpp):
    spec = get_tessera_family(family)
    out = tessera_tensor_payload_breakdown(
        SHAPE, family=spec, body_rate_q256=q256, span=1, scale_plane="s6b",
    )
    forest = _forest_bpp(family, q256, SHAPE, recipe_from_wire_names(1, "s6b"))
    assert Fraction(*out["exact_bpw_rational"]) - forest - _side_bpp(out) == Fraction(
        int(bpp * 256), 256)
    # ...and the artifact weighs the forest more than the published figure.
    assert out["exact_bpw"] > bpp
    assert out["schema"] == TESSERA_TENSOR_PAYLOAD_SCHEMA
    assert out["wire_schema"] == "prismaquant.tessera.v1"
    assert out["trellis_span"] == 1 and out["scale_contract"] == "s6b"


@pytest.mark.parametrize("family,q256,bpp", DEFAULT_WIRE)
def test_the_default_wire_prices_the_bytes_the_exporter_writes(family, q256, bpp):
    """No wire named: the price is the exporter's wire, read from tessera."""
    spec = get_tessera_family(family)
    out = tessera_tensor_payload_breakdown(SHAPE, family=spec, body_rate_q256=q256)
    assert Fraction(*out["exact_bpw_rational"]) - _forest_bpp(
        family, q256, SHAPE) - _side_bpp(out) == Fraction(int(bpp * 2 ** 20), 2 ** 20)
    # The wire is read off the recipe, not asserted as a constant: which body
    # and plane this rung gets is tessera's decision per (grid, rung).
    wire = tessera_wire_recipe(spec, q256)
    assert out["trellis_span"] == wire.span
    assert out["scale_contract"] == scale_plane_name(wire.scale_plane)
    assert out["body_kind"] == wire.body.name.lower()
    # and the revalidation re-derives the same wire from the record itself
    assert validate_tessera_tensor_payload_breakdown(out)["exact_bpw"] == out["exact_bpw"]


def test_every_family_prices_at_the_bounds_it_advertises():
    """Catches the arity bug: a k=2 code spans k rows, so the code grid is
    `rows // k`.  Priced without that, k=2 families came out at exactly `k`
    times their real cost -- LM64 k=2 at 11.5 bpp against a 6.00 ceiling."""
    for spec in enumerate_grid_space():
        rungs = realisable_rungs(spec)
        # No family advertises a closed-form interval any more: every wire
        # charges something per unit -- a window table, a CHANNEL row field,
        # a TCQ forest -- so both ends are priced at a shape, on the wire the
        # exporter writes AT THAT RUNG.  The rung matters as well as the
        # shape: BF16's window widens from L=14 to L=16 to hold a rate-16
        # position (``export._window_bits_for``), and a TCQ schedule that
        # spans two rates carries two forests.  What is asserted is that the
        # two PrismaQuant accountants -- the closed form and the layout --
        # give one number.
        for rung in (rungs[0], rungs[-1]):
            wire = tessera_wire_recipe(spec, rung)
            out = tessera_tensor_payload_breakdown(
                SHAPE, family=spec, body_rate_q256=rung, recipe=wire,
            )
            priced = Fraction(*out["exact_bpw_rational"])
            assert priced - _side_bpp(out) == artifact_bpp(
                spec, rung, recipe=wire, shape=SHAPE), (spec.name, rung)


def test_bytes_are_monotone_in_the_rung():
    """A rate axis the allocator can search has to be ordered, and it is.

    This assertion was inverted for part of 2026-09-01 -- "every rung of a
    family serialises to the identical byte count" -- which was true of the
    serialiser and false of the format.  Bytes rise with the rung again, and
    strictly: two rungs pricing the same would mean the COMPLETION plane had
    gone back to absorbing what BODY gives up."""
    spec = get_tessera_family("TESSERA_E4M3_K1")
    sizes = [
        tessera_tensor_payload_breakdown(
            SHAPE, family=spec, body_rate_q256=q
        )["total_bytes"]
        for q in realisable_rungs(spec, step_q256=64)
    ]
    assert sizes == sorted(sizes), sizes
    assert len(set(sizes)) == len(sizes), sizes


def test_a_schedule_that_does_not_realise_its_rung_is_refused():
    """Otherwise a candidate is priced for a unit the artifact does not hold."""
    spec = get_tessera_family("TESSERA_E4M3_K1")
    honest = spec.column_schedule(1024, 4096)
    tampered = (honest[0] + 1,) + honest[1:]
    with pytest.raises(TesseraFormatError, match="not rung"):
        tessera_tensor_payload_breakdown(
            SHAPE, family=spec, body_rate_q256=1024, schedule=tampered
        )


def test_an_edited_footprint_fails_its_own_content_address():
    spec = get_tessera_family("TESSERA_E2M1_K1")
    out = tessera_tensor_payload_breakdown(SHAPE, family=spec, body_rate_q256=768)
    assert validate_tessera_tensor_payload_breakdown(out) == out
    edited = dict(out)
    edited["total_bytes"] = out["total_bytes"] - 1024
    with pytest.raises(TesseraFormatError, match="does not address its own"):
        validate_tessera_tensor_payload_breakdown(edited)


def test_rows_must_divide_by_the_arity():
    spec = get_tessera_family("TESSERA_E2M1_K2")
    with pytest.raises(TesseraFormatError, match="not a multiple of arity"):
        tessera_tensor_payload_breakdown(
            (4095, 4096), family=spec, body_rate_q256=896
        )


def test_a_partial_trailing_superblock_is_priced_as_tessera_prices_it():
    """The wire holds a trailing partial superblock, so the price does (#1849).

    4000 columns are 15 whole superblocks and 160 more.  This test used to
    require a refusal here, which is how 128-column KDA gate units crashed the
    attention census; the price is now whatever Tessera's own accountant says.
    """
    from tessera.control import unit_wire_bits

    spec = get_tessera_family("TESSERA_E2M1_K1")
    breakdown = tessera_tensor_payload_breakdown(
        (4096, 4000), family=spec, body_rate_q256=768
    )
    assert 8 * breakdown["payload_bytes"] == unit_wire_bits("E2M1", 768, 4096, 4000)


def test_a_rung_whose_quota_does_not_close_over_the_columns_is_refused():
    """What the superblock refusal stood in for: a rung that does not exist.

    R511 does not close its quota over 320 columns, so there is no such unit
    to price, and the refusal arrives in this module's error type.
    """
    spec = get_tessera_family("TESSERA_E2M1_K1")
    with pytest.raises(TesseraFormatError):
        tessera_tensor_payload_breakdown(
            (96, 320), family=spec, body_rate_q256=511
        )


def test_the_lane_travels_with_the_price():
    """A byte win on a lane with no runtime is not a byte win."""
    stock = tessera_tensor_payload_breakdown(
        SHAPE, family=get_tessera_family("TESSERA_E2M1_K2"), body_rate_q256=896
    )
    kernel = tessera_tensor_payload_breakdown(
        SHAPE, family=get_tessera_family("TESSERA_LM16_K2"), body_rate_q256=896
    )
    assert stock["lane"] == "stock" and stock["materialises"] is True
    assert stock["terminal_format"] == "NVFP4"
    assert kernel["lane"] == "kernel" and kernel["materialises"] is False
    assert kernel["terminal_format"] is None
    # Same rung, same bytes: the lane is about serving, not size.
    assert stock["total_bytes"] == kernel["total_bytes"]


# --- the allocator, end to end ---------------------------------------------

def _price(spec, q256, dloss=1.0):
    schedule = spec.column_schedule(q256, SHAPE[1])
    # The coset trellis ships an anchor table per distinct rate; the window
    # body's ALPHABET plane *is* its 2^L table and is already priced, so
    # supplying anchors alongside it is refused rather than double-counted.
    window = tessera_wire_recipe(spec, q256).body is BodyKind.WINDOW
    alphabets = (
        {} if window
        else {r: tuple(range(1 << (r + 1))) for r in set(schedule)}
    )
    return build_tessera_allocator_candidate(
        "layers.0.mlp.gate_proj", SHAPE, family=spec, body_rate_q256=q256,
        layout="tight", schedule=schedule, alphabets=alphabets,
        predicted_dloss=dloss, predicted_dloss_stderr=0.0,
        target_profile="research",
    )


@pytest.mark.parametrize("family,q256,bpp", DEFAULT_WIRE)
def test_the_allocator_prices_a_tessera_rung(family, q256, bpp):
    """The allocator prices what the exporter writes: the default wire."""
    candidate = _price(get_tessera_family(family), q256)
    assert candidate.family == family
    assert candidate.body_rate_q256 == q256
    assert candidate.n_params == SHAPE[0] * SHAPE[1]
    assert candidate.memory_bytes * 8 == pytest.approx(
        candidate.bits_per_param * candidate.n_params, rel=1e-9
    )
    # On the coset trellis, strictly *above* the ladder figure, because
    # `_price` supplies the anchor tables and they are real bytes.  The
    # published ladder quotes body+scale; a priced candidate also carries its
    # alphabets, and pretending otherwise would understate every artifact by
    # the side information it must ship.  The window body has no separate
    # anchor table -- its ALPHABET plane is the 2^L window and the ladder
    # figure already includes it -- so there the two are equal.
    # The container side bytes (manifest, headers) are priced on top of the
    # plane region (#1609); peel them off through the accountant's own field
    # so this still compares the plane-region price with the ladder.
    side = float(_side_bpp(dict(tessera_tensor_payload_breakdown(
        SHAPE, family=get_tessera_family(family), body_rate_q256=q256,
        unit_id="layers.0.mlp.gate_proj.weight",
    ))))
    assert side > 0
    plane_bpp = candidate.bits_per_param - side
    window = tessera_wire_recipe(family, q256).body is BodyKind.WINDOW
    if window:
        assert plane_bpp == pytest.approx(bpp, abs=1e-9)
    else:
        assert plane_bpp > bpp
        assert plane_bpp - bpp < 1e-3


def test_the_rung_axis_is_a_rate_axis_the_allocator_can_search():
    """Adjacent rungs differ, and differ in order.

    This is the load-bearing claim behind treating Tessera as a continuously
    rateable format, and it briefly read the other way -- "the serialised
    payload is one size per family, so the only non-dominated rung is the
    family's top one".  A Tessera menu is not a menu of families each
    contributing one size; it is a continuum at a 1/256-bpp quantum, which is
    the whole reason the DP wants this format.

    One q256 step is 1/256 of a bit per weight, so adjacent rungs differ by a
    few parts in 10^3 -- small, but ordered and real, unlike the anchor-table
    side information that was mistaken for it.
    """
    spec = get_tessera_family("TESSERA_E4M3_K1")

    rungs = (1020, 1021, 1022, 1023, 1024)
    outs = [
        tessera_tensor_payload_breakdown(SHAPE, family=spec, body_rate_q256=q)
        for q in rungs
    ]
    # The plane-region rate; the container side bytes are a separate term.
    bodies = [out["exact_bpw"] - _side_bpp(out) for out in outs]
    assert bodies == sorted(bodies) and len(set(bodies)) == len(rungs)
    for lower, upper in zip(bodies, bodies[1:]):
        assert upper - lower == Fraction(1, 256)
    totals = [out["exact_bpw"] for out in outs]
    assert totals == sorted(totals) and len(set(totals)) == len(rungs)

    bpps = [_price(spec, q).bits_per_param for q in rungs]
    assert bpps == sorted(bpps), bpps


# --------------------------------------------- the two accountants are one


@pytest.mark.parametrize("q256", [128, 384, 640, 768, 896])
def test_the_registry_and_the_footprint_price_the_same_bytes(q256):
    """``FormatSpec`` and ``tessera_footprint`` must not be two opinions.

    They are read by different consumers: the DP's per-format bit cost goes
    through ``FormatSpec.effective_bits_for_shape``
    (``allocator_solver.py:748``) and the byte-budget gate goes through
    ``FormatSpec.memory_bytes_for_shape`` (``footprint.py``), while the
    Tessera candidate builder prices with ``tessera_tensor_payload_breakdown``.
    They disagreed: the registry charged ``ceil(artifact_bpp)`` *plus* a group
    scale term on top of a rate that already included the scale planes, so
    R896 priced at 4.25 bpp against an artifact that is 4.00.  The allocator
    was ranking Tessera against NVFP4 on a 6.25% overcharge it invented, which
    is principle 8's drift with the two halves inside one repository.
    """
    from prismaquant import format_registry as fr

    shape = (4096, 1536)
    spec = fr.get_format(f"TESSERA_E2M1_K2_R{q256}")
    breakdown = dict(
        tessera_tensor_payload_breakdown(
            shape, family="TESSERA_E2M1_K2", body_rate_q256=q256
        )
    )
    assert spec.memory_bytes_for_shape(shape) == breakdown["total_bytes"]


@pytest.mark.parametrize("q256", [128, 384, 640, 768, 896])
def test_the_rung_name_is_the_rate(q256):
    """The R-number is the body rate, and the registry reads it as a size.

    What sits on top of the body is the *rung's own wire*.  At the coset
    trellis's cap (R896) that is the span-2 LUT16 pair, a quarter-bit of plane
    plus a quarter-bit of labels; below the cap E2M1x2 is the window body over
    the same plane since 2026-09-02, which pays no labels and instead pays its
    2^12-byte table once per unit.  For part of 2026-09-01 this asserted the
    family cap at every rung instead, because the serialiser was writing the
    COMPLETION plane at its full ``cap - R`` width whatever depth the encoder
    spent.  Both readings have been wrong in opposite directions by the same
    amount, which is why this pins the formula rather than a single number.
    """
    from prismaquant import format_registry as fr

    shape = (4096, 1536)
    spec = fr.get_format(f"TESSERA_E2M1_K2_R{q256}")
    wire = tessera_wire_recipe("TESSERA_E2M1_K2", q256)
    extra = Fraction(64, 256)                       # LUT16: a nibble per 16
    if wire.body is BodyKind.WINDOW:
        extra += Fraction((1 << wire.window_bits) * 8, shape[0] * shape[1])
    else:
        extra += Fraction((wire.span - 1) * 256, wire.span * 2) / 256
        # ...and the forest, which is the third per-unit term and was priced
        # at zero until 2026-09-03 (#126).
        extra += _forest_bpp("TESSERA_E2M1_K2", q256, shape, wire)
    # ...and the container side bytes (#1609), read from the accountant's own
    # field: they are measured against Tessera's writer in
    # the container side-byte tests below and are not restated here.
    extra += _side_bpp(dict(tessera_tensor_payload_breakdown(
        shape, family="TESSERA_E2M1_K2", body_rate_q256=q256
    )), shape)
    want = Fraction(q256, 256) + extra
    assert spec.bits_for_shape(shape) == want * shape[0] * shape[1]
    assert spec.effective_bits_for_shape(shape) == float(want)


def test_an_exact_rate_is_the_whole_rate_not_a_body_rate():
    """Declaring ``exact_bits_per_param`` must *replace* the group-scale term.

    If it were additive, every Tessera rung would be overcharged by
    ``scale_bits/group_size`` -- silently, since both numbers are plausible.
    """
    from fractions import Fraction

    from prismaquant import format_registry as fr

    spec = fr.FormatSpec(
        name="EXACTLY_FOUR", weight_bits=4, group_size=32, scale_bits=8,
        scale_dtype_name="fp8_e4m3", weight_element_dtype="fp4_e2m1",
        exact_bits_per_param=Fraction(4),
    )
    assert spec.effective_bits_for_shape((256, 256)) == 4.0


# ------------------------------------ the accountants price the whole grammar

RECIPE_SHAPES = ((2048, 4096), (96, 768))
# ------------------------------------------------------------------ the sweep
#
# The families are ASKED FOR, not typed. This was a hand-written 3-tuple
# (`("TESSERA_E2M1_K1", "TESSERA_E2M1_K2", "TESSERA_E4M3_K1")`) in the two
# strongest byte-identity proofs in the tree, so the 16-bit family -- live in
# `menu_families()` since the anchor wall became the TCQ body's -- was never
# priced by either, and mis-charging its window table at one byte instead of
# two passed both (#154). `menu_families()` is the roster the DP prices, and it
# grows on a Tessera release without either sweep being edited.
#
# The recipes are two sets unioned: the labelled grammar wires below, which
# deliberately include wires no family writes today because the default moves,
# and each family's OWN resolved wires -- the pattern
# `test_the_hessian_applies_exactly_where_tessera_says_it_does` uses -- so a
# family whose body varies across its rate axis (E2M1x2 is WINDOW below the
# coset cap and TCQ at it) is priced on both.

def _rungs_under(spec, wire):
    """Cheapest, middle and dearest rung this (family, wire) can express.

    A window body of L bits refuses a schedule whose widest column rate
    exceeds L (`tessera_footprint.py`, "window_bits {L} cannot hold a rate-"),
    and a column rate is bits per CODE, covering `arity` weights -- so the
    rung ceiling the window imposes is `L * Q256_UNIT // arity`, in the same
    q256 bits-per-weight units the bounds use. That is a bound on the schedule
    MEAN, hence necessary rather than sufficient (a schedule's max rate may
    exceed its mean); the pricing calls below are what prove each swept rung
    actually expressible. BF16 under an L=8 wire tops out at rate 8, not 16.
    Derived from the wire rather than skipped with a try/except, so a
    combination that stops being expressible shrinks the sweep visibly instead
    of being swallowed.
    """
    lo, hi = family_q256_bounds(spec, wire)
    if BodyKind(wire.body) is BodyKind.WINDOW:
        hi = min(hi, wire.window_bits * Q256_UNIT // spec.arity)
    assert lo <= hi, (spec.name, wire, lo, hi)
    return (lo, (lo + hi) // 2, hi)


@pytest.fixture(scope="module")
def family_wire_cases(wire_recipes):
    """Every menu family crossed with the grammar wires and its own wires."""
    from prismaquant.tessera_wire_plan import menu_families

    families = menu_families()
    reps = []
    for spec in families:
        for label, wire in wire_recipes:
            reps.append((spec, label, wire))
        own = {}
        for rung in realisable_rungs(spec):
            wire = tessera_wire_recipe(spec, rung)
            key = (wire.body.name, scale_plane_name(wire.scale_plane),
                   wire.window_bits, wire.span)
            own.setdefault(key, wire)
        for key, wire in sorted(own.items()):
            reps.append((spec, f"its own wire {key}", wire))

    # Non-vacuity, and it bites per family rather than in total: an emptied
    # `menu_families` or a family whose `realisable_rungs` came back empty
    # would otherwise shrink the sweep without changing an assertion.
    assert len(families) >= 2, [f.name for f in families]
    assert {spec.name for spec, _, _ in reps} == {f.name for f in families}
    assert len(reps) > len(families) * len(wire_recipes), len(reps)
    return tuple(reps)


@pytest.fixture(scope="module")
def wire_recipes():
    return (
        ("the exporter's default", tessera_wire_recipe("TESSERA_E2M1_K2")),
        ("span 1 / s6b (minor 0)", recipe_from_wire_names(1, "s6b")),
        ("tcq / channel (minor 3)", recipe_from_wire_names(2, "channel")),
        ("window L=8 / lut16 (minor 2)", recipe_from_wire_names(1, "lut16", "window", 8)),
        ("window L=8 / channel", recipe_from_wire_names(1, "channel", "window", 8)),
    )


@pytest.mark.parametrize("shape", RECIPE_SHAPES)
def test_the_footprint_prices_the_recipe_the_calculator_prices(shape, family_wire_cases):
    """Three accountants, one number, across the whole grammar.

    ``tessera.calculator.terminal_rate`` is the authority; PrismaQuant's
    closed form (``artifact_bpp``) is what the DP reads and its byte path
    (``tessera_tensor_payload_breakdown``) is what the budget gate reads.  They
    are pinned together here for every body, span and scale plane the wire has,
    not just for the one the exporter writes today, because the default is
    going to move and a test of the default would go quiet exactly then.
    """
    from tessera.calculator import terminal_rate

    rows, columns = shape
    reps = family_wire_cases
    checked = 0
    for spec, label, wire in reps:
        plane = scale_plane_name(wire.scale_plane)
        for q in _rungs_under(spec, wire):
            breakdown = tessera_tensor_payload_breakdown(
                shape, family=spec, body_rate_q256=q, recipe=wire)
            # Plane-region rate: the container side bytes (#1609) are a
            # separate term the calculator does not model.
            priced = (Fraction(*breakdown["exact_bpw_rational"])
                      - _side_bpp(breakdown, shape))
            closed = artifact_bpp(spec, q, 0, recipe=wire, shape=shape)
            exact = terminal_rate(
                q * spec.arity, rows, columns,
                with_scale_base=plane == "s6b",
                with_scale_refine=plane in ("s6b", "lut16"),
                with_row_scale=plane == "channel",
                span=wire.span, cap=family_rate_cap(spec, wire),
                arity=spec.arity, completion=0, window_bits=wire.window_bits,
                # The GRID's answer for the code width, so the authority is not
                # handed PrismaQuant's re-statement of it (#154): every other
                # term here is computed, this one is read, and BF16's code IS a
                # bf16 word.  ``with_forest`` defaults off so the calculator's
                # published figures keep meaning the position-domain rate they
                # were derived as; a caller pricing a whole unit passes True
                # (#126).
                code_bytes=spec.payload_grid().code_bytes,
                with_forest=BodyKind(wire.body) is BodyKind.TCQ,
            )
            assert priced == exact == closed, (label, spec.name, q, shape)
            checked += 1
    assert checked == len(reps) * 3, (checked, len(reps))
    planes = {scale_plane_name(w.scale_plane) for _, _, w in reps}
    bodies = {BodyKind(w.body) for _, _, w in reps}
    assert planes >= {"s6b", "lut16", "channel"}, planes
    assert bodies == {BodyKind.TCQ, BodyKind.WINDOW}, bodies


def test_the_channel_row_field_is_per_output_channel_not_per_code_row():
    """The bug the geometry convention was migrated to prevent.

    The footprint used to declare the layout in *code* space -- ``rows/arity``
    rows with the group geometry divided by the same factor -- which cancels
    exactly for the per-code and per-block planes, so every TCQ artifact priced
    identically either way.  It does not cancel for a per-*row* plane: DIAG_SV
    holds one fp16 per **output channel** (``tessera.layout._counts_for``), and
    a tuple code covers ``arity`` of them, so code-space rows under-declared a
    CHANNEL scale plane by exactly the arity.  The convention is now the wire's
    -- weight-space ``Geometry`` plus an explicit ``arity``, what
    ``tessera.unit_artifact`` and ``tessera.calculator`` both use.
    """
    from prismaquant.tessera_formats import recipe_from_wire_names

    rows, columns = 2048, 4096
    # Span 1, so the body plane is exactly the rung's bits per position and
    # whatever is left over is the scale plane.
    channel = recipe_from_wire_names(1, "channel")
    lut = recipe_from_wire_names(1, "lut16")

    k1 = tessera_tensor_payload_breakdown(
        (rows, columns), family="TESSERA_E2M1_K1", body_rate_q256=768,
        recipe=channel)
    k2 = tessera_tensor_payload_breakdown(
        (rows, columns), family="TESSERA_E2M1_K2", body_rate_q256=896,
        recipe=channel)
    # 2048 output rows x fp16 = 4096 bytes of row field, at BOTH arities.  A
    # code-space geometry would have charged k=2 half of that.
    for breakdown, body_bits_per_position, rung in (
        (k1, Fraction(3), 768), (k2, Fraction(7, 2), 896),
    ):
        body_bytes = int(body_bits_per_position * rows * columns) // 8
        # The forest rides along on a TCQ body whatever the scale plane is, so
        # it is subtracted here rather than folded into the row field (#126).
        forest = int(_forest_bpp(
            breakdown["family"], rung, (rows, columns), channel)
            * rows * columns) // 8
        side = int(breakdown["container_side_bytes"])   # #1609, not a plane
        assert (breakdown["total_bytes"] - side - body_bytes - forest
                == rows * 2)

    # And the row field really is the whole plane: dropping to a block plane
    # swaps 16 bits per row for 4 bits per 16 weights.
    k2_lut = tessera_tensor_payload_breakdown(
        (rows, columns), family="TESSERA_E2M1_K2", body_rate_q256=896,
        recipe=lut)
    # Both are TCQ over the same schedule, so the forest cancels in the diff.
    plane_delta = ((k2_lut["total_bytes"] - int(k2_lut["container_side_bytes"]))
                   - (k2["total_bytes"] - int(k2["container_side_bytes"])))
    assert plane_delta == rows * columns // 16 // 2 - rows * 2


def test_footprint_reader_refuses_an_unknown_wire_body_without_changes():
    payload = tessera_tensor_payload_breakdown(
        SHAPE, family="TESSERA_E4M3_K1", body_rate_q256=1024)
    payload["body_kind"] = "unknown"
    before = deepcopy(payload)
    with pytest.raises(TesseraFormatError) as error:
        validate_tessera_tensor_payload_breakdown(payload)
    assert str(error.value) == "unknown body 'unknown'; tcq or window"
    assert payload == before


def test_a_window_or_channel_footprint_revalidates_as_itself(wire_recipes):
    """A recorded footprint carries the recipe it priced, not the default.

    ``validate_tessera_tensor_payload_breakdown`` re-derives the arithmetic
    rather than trusting it, so it has to rebuild the same wire -- body, window
    width, span and plane -- from the report.  Without the body and window
    fields a WINDOW footprint would be re-priced as a TCQ one and fail its own
    revalidation, which is the shape of the failure the recipe fields exist to
    prevent: a report that is refused for naming the truth.
    """
    for _label, wire in wire_recipes:
        breakdown = tessera_tensor_payload_breakdown(
            (2048, 4096), family="TESSERA_E4M3_K1", body_rate_q256=1024,
            recipe=wire)
        assert validate_tessera_tensor_payload_breakdown(breakdown) == breakdown

    window = recipe_from_wire_names(1, "channel", "window", 8)
    breakdown = dict(tessera_tensor_payload_breakdown(
        (2048, 4096), family="TESSERA_E4M3_K1", body_rate_q256=1024,
        recipe=window))
    assert breakdown["body_kind"] == "window"
    assert breakdown["window_bits"] == 8
    assert breakdown["scale_contract"] == "channel"
    assert breakdown["rate_cap"] == 8              # payload_bits, not minus one
    # The window table is charged: 2^8 one-byte grid codes, inline in the unit.
    assert breakdown["alphabet_bytes"] == 256

    # A report that lies about its body no longer addresses its own contents.
    breakdown["body_kind"] = "tcq"
    breakdown["window_bits"] = 0
    with pytest.raises(TesseraFormatError):
        validate_tessera_tensor_payload_breakdown(breakdown)


def test_the_route_travels_with_the_price_and_it_needs_the_plane():
    """A byte win on a route no kernel takes is not a byte win (principle 12).

    ``lane`` is the *grid's* question -- can these values be a hardware format
    at all.  Whether they actually materialise takes the scale plane too: an
    E4M3 tile over a per-16 block plane is FP8 bytes that no stock kernel
    reads, and an E2M1 tile over a per-channel plane is not the NVFP4 layout.
    """
    from prismaquant.tessera_formats import recipe_from_wire_names

    block = recipe_from_wire_names(2, "lut16")
    channel = recipe_from_wire_names(2, "channel")
    shape = (2048, 4096)

    nvfp4 = tessera_tensor_payload_breakdown(
        shape, family="TESSERA_E2M1_K2", body_rate_q256=896, recipe=block)
    assert nvfp4["lane"] == "stock" and nvfp4["materialises"] is True
    assert nvfp4["terminal_format"] == "NVFP4"
    assert nvfp4["activation_contract"] == "w4a4-nvfp4-e2m1-group16-ue4m3"
    from prismaquant import format_registry as fr
    assert nvfp4["min_capability_sm"] == fr.get_format("NVFP4").min_capability_sm

    fp8 = tessera_tensor_payload_breakdown(
        shape, family="TESSERA_E4M3_K1", body_rate_q256=1024, recipe=channel)
    assert fp8["lane"] == "stock" and fp8["materialises"] is True
    assert fp8["terminal_format"] == "FP8_E4M3"
    assert fp8["activation_contract"] == "w8a8-dynamic-e4m3-channel"
    assert fp8["min_capability_sm"] == fr.get_format("FP8_E4M3").min_capability_sm

    for family, rung, wire in (("TESSERA_E4M3_K1", 1024, block),
                               ("TESSERA_E2M1_K2", 896, channel)):
        kernel = tessera_tensor_payload_breakdown(
            shape, family=family, body_rate_q256=rung, recipe=wire)
        # Stock-lane grid, kernel-lane route: the plane is the other half.
        assert kernel["lane"] == "stock"
        assert kernel["materialises"] is False
        assert kernel["terminal_format"] is None
        assert kernel["activation_contract"] == "w?a16-tessera-kernel-decode"


def test_current_bf16_default_reach_metadata_round_trips_at_partial_shape():
    wire = tessera_wire_recipe("TESSERA_BF16_K1", 1024)
    out = tessera_tensor_payload_breakdown((8192, 128),
        family="TESSERA_BF16_K1", body_rate_q256=1024, recipe=wire, unit_id="kda.weight")
    assert out["channel_sigma"] == wire.channel_sigma
    assert validate_tessera_tensor_payload_breakdown(out) == out
    candidate = build_tessera_allocator_candidate("kda", (8192, 128),
        family="TESSERA_BF16_K1", body_rate_q256=1024, layout="tight",
        schedule=None, alphabets=None, predicted_dloss=1.0, target_profile="research")
    assert candidate.memory_bytes == out["total_bytes"]


@pytest.mark.parametrize("seed,window_sigma,channel_sigma",
    [(0, None, None), (7, None, None), (7, 0.5, None), (0, None, 1.0), (7, 0.5, 1.0)])
def test_recorded_window_reach_fields_survive_exact_byte_revalidation(seed, window_sigma, channel_sigma):
    from prismaquant.tessera_formats import recipe_from_wire_names
    wire = recipe_from_wire_names(1, "channel", "window", 14,
        window_seed=seed, window_sigma=window_sigma, channel_sigma=channel_sigma)
    out = tessera_tensor_payload_breakdown((256, 256),
        family="TESSERA_BF16_K1", body_rate_q256=1024, recipe=wire)
    assert out["window_seed"] == seed
    assert out["window_sigma"] == window_sigma
    assert out["channel_sigma"] == channel_sigma
    assert validate_tessera_tensor_payload_breakdown(out) == out


@pytest.mark.parametrize("structure,rung,table_size", [
    ("dense", 768, 16384), ("routed_moe", 768, 16384),
    ("dense", 896, 16384), ("routed_moe", 896, 16384), (None, 768, 4096),
    (None, 896, None),
])
def test_named_price_covers_the_pinned_writer(structure, rung, table_size):
    from prismaquant import format_registry as fr
    from tessera.export import encode_linear_planes
    from tessera.fused import pack_fused
    from tessera.container import parse
    from tessera.encoder_identity import _fixture_weight

    family = get_tessera_family("TESSERA_E2M1_K2")
    shape = (64, 32)
    role = "down_proj"
    name = "model." + "long_module." * 12 + role + ".weight"
    wire = tessera_formats.tessera_served_wire_recipe(family, rung, structure=structure)
    weight = _fixture_weight().reshape(shape)
    exported, _, _ = encode_linear_planes(
        weight, grid=family.payload_grid(), q256=rung, name=name, verify=False,
        body=wire.body, span=wire.span, scale_plane=wire.scale_plane,
        window_bits=wire.window_bits, window_seed=wire.window_seed,
        window_sigma=wire.window_sigma, channel_sigma=wire.channel_sigma)
    actual = parse(exported.blob)
    assert actual.manifest.branch.unit_id == name
    price = tessera_tensor_payload_breakdown(
        shape, family=family, body_rate_q256=rung, structure=structure,
        unit_id=name, member_name=role)
    rate = fr.get_format(f"{family.name}_R{rung}").bits_for_shape_fn
    assert rate.unit_bytes(shape, name, structure) == price["total_bytes"] - len(role)
    assert price["body_kind"] == ("window" if table_size else "tcq")
    if table_size:
        assert price["alphabet_bytes"] == table_size
    assert price["payload_bytes"] == len(actual.plane_region)
    assert validate_tessera_tensor_payload_breakdown(price) == price
    blob = pack_fused([(role, shape[0], exported.blob)])
    assert 0 <= price["total_bytes"] - len(blob) <= price["ratio_slack_bytes"]
    short = tessera_tensor_payload_breakdown(
        shape, family=family, body_rate_q256=rung, structure=structure,
        unit_id=role, member_name=role)
    # Both IDs use ASCII. Only the long ID needs a two-byte varint length.
    assert price["total_bytes"] - short["total_bytes"] == len(name) - len(role) + 1


def test_packed_3d_stack_matches_shape_rate_plus_unit_id_delta():
    from prismaquant import format_registry as fr

    spec = fr.get_format("TESSERA_E2M1_K2_R768")
    rate = spec.bits_for_shape_fn
    parent = "model.layers.1.mlp.experts"
    name = parent + ".down_proj"
    shape = (11, 64, 128)
    expected = 0
    keys = set()
    for expert in range(11):
        module = f"{parent}.{expert}.down_proj"
        unit = tessera_tensor_payload_breakdown(
            (64, 128), family=rate.family, body_rate_q256=768,
            structure="routed_moe", unit_id=module + ".weight")
        expected += unit["total_bytes"]
        keys.add(module + ".input_global_scale")
    assert rate.unit_bytes(shape, name, "routed_moe") == expected
    # Base pricing + delta matches unit_bytes identically.
    base, plen = rate.base_unit_pricing(shape, "routed_moe")
    assert rate.unit_bytes_from_base(shape, name, base, plen) == expected
    assert set(rate.input_scale_keys(name, shape, "routed_moe", None)) == keys
    # Structure-free research pricing matches __call__ geometry (11 x (64, 128))
    # plus exact per-expert unit_id text deltas.
    expected_research = sum(
        tessera_tensor_payload_breakdown(
            (64, 128), family=rate.family, body_rate_q256=768,
            unit_id=f"{parent}.{expert}.down_proj.weight")["total_bytes"]
        for expert in range(11)
    )
    assert rate.unit_bytes(shape, name, None) == expected_research
    assert int(rate(shape)) == 11 * 8 * tessera_tensor_payload_breakdown(
        (64, 128), family=rate.family, body_rate_q256=768)["total_bytes"]


def test_unit_bytes_does_not_abort_before_admission_on_unattested_structure(monkeypatch):
    from prismaquant import format_registry as fr

    # Pricing runs before per-unit admission masking in build_candidates: an
    # unattested (family, rung, structure) must stay non-fatal in unit_bytes so
    # admission masks that rung per unit instead of aborting the whole run.
    spec = fr.get_format("TESSERA_E2M1_K2_R896")
    rate = spec.bits_for_shape_fn
    monkeypatch.setattr(
        tessera_formats, "_served_route_refusal",
        lambda *_args, **_kwargs: "simulated unattested structure",
    )
    with pytest.raises(tessera_formats.TesseraRouteRefused):
        tessera_formats.tessera_served_wire_recipe(
            "TESSERA_E2M1_K2", 896, structure="routed_moe")
    name = "model.layers.1.mlp.experts.0.down_proj.weight"
    got = rate.unit_bytes((64, 256), name, "routed_moe")
    served_wire = tessera_formats.tessera_served_wire_recipe(
        "TESSERA_E2M1_K2", 896, structure="routed_moe", refuse_unattested=False)
    want = tessera_tensor_payload_breakdown(
        (64, 256), family="TESSERA_E2M1_K2", body_rate_q256=896,
        recipe=served_wire, unit_id=name)["total_bytes"]
    assert got == want


def test_a4_scale_keys_and_weight_spans_match_the_pinned_serving_writer(tmp_path, monkeypatch):
    import json
    import struct
    import sys
    from pathlib import Path
    from prismaquant import format_registry as fr
    from tessera import encode, export_serving
    from tessera.cached_unit import tensor_identity
    from tessera.container import parse
    from tessera.encoder_identity import _fixture_weight, encoder_fixture_id
    from tessera.fused import pack_fused, parse_fused
    from tessera.shared_alphabet import SIDECAR_NAME, hydrate_shared_alphabet, read_shared_tables
    from tessera.unit_codec import window_table_bytes

    src = tmp_path / "source"
    src.mkdir()
    out = tmp_path / "out"
    attn = "model.layers.0.self_attn"
    dense = "model.layers.0.mlp"
    stack = "model.layers.1.mlp.experts"
    qkv_roles = [f"{attn}.{role}.weight" for role in ("q_proj", "k_proj", "v_proj")]
    gate_up_roles = [f"{dense}.{role}.weight" for role in ("gate_proj", "up_proj")]
    unfused_dense = [f"{dense}.down_proj.weight"]
    dense_all = qkv_roles + gate_up_roles + unfused_dense
    routed = [f"{stack}.0.{role}.weight" for role in ("gate_proj", "up_proj", "down_proj")]
    # Native E2M1 routed stacks require cols >= 256 (multiple of 64) for both
    # w13 (cols=hidden_size) and w2 (cols=moe_intermediate_size).
    config = {"architectures": ["TestForCausalLM"], "num_hidden_layers": 2,
              "hidden_size": 256, "moe_intermediate_size": 256, "num_experts": 1}
    (src / "config.json").write_text(json.dumps(config))
    row = _fixture_weight().reshape(-1)[:256]
    tensors = {key: row.repeat(32 if key in dense_all else 256, 1).bfloat16()
               for key in dense_all + routed}
    export_serving.save_serving_shard(tensors, src / "model.safetensors")
    donor = tmp_path / "scales.safetensors"
    export_serving.save_serving_shard(
        {key.removesuffix(".weight") + ".input_global_scale": row.new_ones(1)
         for key in tensors}, donor)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict.fromkeys([*dense_all, stack], {"grid": "E2M1x2", "q256": 896})))
    pin = Path(tessera_formats.__file__).with_name("tessera_runtime") / "tessera_serving_runtime_pin.json"
    monkeypatch.setenv("TESSERA_GIT", json.loads(pin.read_text())["commit"])
    monkeypatch.setattr(sys, "argv", ["export_serving", str(src), str(out), "--grid", "E2M1x2",
                        "--q256", "896", "--device", "cpu", "--no-verify", "--input-scales",
                        str(donor), "--plan-json", str(plan), "--allow-unrouted", "--allow-unserveable"])
    # All roles of each shape have identical weights. Reuse exact trellis answers across roles.
    encoder_fixture_id()
    solve = encode.viterbi_window
    windows = {}

    def reuse_window(targets, vectors, window_bits, rate, *, weights=None, nonfinite, **options):
        inputs = tuple(tensor_identity(t)["sha256"] if t is not None else None
                       for t in (targets, vectors, weights))
        key = (window_bits, rate, inputs, tuple(sorted(options.items())))
        if key not in windows:
            flag = nonfinite.new_zeros(())
            windows[key] = (*solve(targets, vectors, window_bits, rate, weights=weights, nonfinite=flag, **options), flag)
        states, error, flag = windows[key]
        nonfinite.logical_or_(flag)
        return states.clone(), error

    monkeypatch.setattr(encode, "viterbi_window", reuse_window)
    export_serving.main()
    shard = out / "model.safetensors"
    with shard.open("rb") as file:
        header_len = struct.unpack("<Q", file.read(8))[0]
        header = json.loads(file.read(header_len))
        data_base = 8 + header_len
        raw_by_key = {}
        for key, entry in header.items():
            if key == "__metadata__":
                continue
            lo, hi = entry["data_offsets"]
            file.seek(data_base + lo)
            raw_by_key[key] = file.read(hi - lo)

    spans = {key: len(blob) for key, blob in raw_by_key.items()
             if key.endswith("input_global_scale")}
    assert spans == {
        f"{attn}.qkv_proj.trellis_input_global_scale": 4,
        f"{dense}.gate_up_proj.trellis_input_global_scale": 4,
        f"{dense}.down_proj.trellis_input_global_scale": 4,
        **{key.removesuffix(".weight") + ".input_global_scale": 4 for key in routed},
    }
    rate = fr.get_format("TESSERA_E2M1_K2_R896").bits_for_shape_fn
    assert {scale for name, tensor in tensors.items() for scale in rate.input_scale_keys(
        name, tensor.shape, "dense" if name in dense_all else "routed_moe", None)} == spans.keys()

    tables = read_shared_tables(out / SIDECAR_NAME)
    assert [len(table) for table in tables.values()] == [16384]
    totals = json.loads((out / export_serving.WIRE_MANIFEST_NAME).read_text())["totals"]
    sidecar = (out / SIDECAR_NAME).stat().st_size
    assert totals["shared_alphabet_bytes"] == sidecar
    assert totals["checkpoint_bytes"] == shard.stat().st_size + sidecar
    frames = [blob for key, blob in raw_by_key.items() if key not in spans]
    assert totals["on_disk_bytes"] == sum(map(len, frames)) + sidecar

    seen_units = set()
    wire_bytes = 0
    for blob in frames:
        members = parse_fused(blob)
        assert pack_fused([(m.name, m.rows, m.blob) for m in members]) == blob
        for member in members:
            stored = parse(member.blob)
            assert stored.manifest.schema_minor == 9
            unit = hydrate_shared_alphabet(member.blob, tables, window_table_bytes)
            parsed = parse(unit)
            uid = parsed.manifest.branch.unit_id
            assert uid in tensors
            seen_units.add(uid)
            structure = "dense" if uid in dense_all else "routed_moe"
            shape = tuple(tensors[uid].shape)
            assert member.rows == shape[0]
            breakdown = tessera_tensor_payload_breakdown(
                shape, family=rate.family, body_rate_q256=896,
                structure=structure, unit_id=uid, member_name=member.name)
            priced = rate.unit_bytes(shape, uid, structure) + rate.unit_name_bytes(uid, shape)
            assert priced == breakdown["total_bytes"]
            assert len(parsed.plane_region) == breakdown["payload_bytes"]
            assert len(stored.plane_region) == breakdown["payload_bytes"] - breakdown["alphabet_bytes"]
            wire_bytes += breakdown["payload_bytes"]
            single = pack_fused([(member.name, member.rows, unit)])
            assert 0 <= priced - len(single) <= breakdown["ratio_slack_bytes"]
            if len(members) == 1:
                reference = len(stored.manifest.encode()) - len(parsed.manifest.encode())
                assert 0 <= priced - breakdown["alphabet_bytes"] + reference - len(blob) <= breakdown["ratio_slack_bytes"]
    assert totals["wire_bytes"] == wire_bytes
    assert seen_units == set(tensors)


# ---------------------------------------------------------------------------
# The byte price covers what a Linear's wire frame carries besides its planes (#1609).
#
# ``tessera.layout`` sizes the plane region only.  A unit on the wire is
# ``container(24 B header + canonical manifest + plane region)`` and the
# exporter frames it in a ``TSRFUSE1`` blob (10 B header, 14 B + name per
# member).  Pricing the plane region alone under-counted every Linear by the
# manifest, the two headers and the member name -- 748 to 812 B on a GLM-5.3
# expert -- so an allocator "fit the card" answer sat below the artifact's real
# size (-28.7 MB over 36,288 routed Linears).
#
# These tests build a real unit with Tessera's own writer
# (``encode_linear_planes`` -> ``pack_fused``) and require the price to be an
# upper bound on the bytes that writer produced, with only a few bytes of
# slack.  Nothing here restates a width: the wire is measured, not derived.
#
# Preserve CI's per-test deadline in PB too; these are CPU wire-contract tests.

# (family, rung, shape).  Covers the CHANNEL plane on the window body and the
# LUT16 plane on both bodies, the three shapes of manifest the writer emits.
# R1023 needs 256 columns for its exact mixed {3, 4} rate schedule, not a
# production-sized row batch.  Eight rows retain independent channel scales;
# the other cases retain large geometry and both LUT16 manifest forms (#1746).
SIDE_CASES = [
    ("TESSERA_E4M3_K1", 1024, (256, 256)),
    ("TESSERA_E4M3_K1", 1023, (8, 256)),
    ("TESSERA_E2M1_K1", 768, (256, 256)),
    ("TESSERA_E2M1_K2", 896, (256, 256)),
]
SIDE_IDS = [f"{family}-R{rung}" for family, rung, _ in SIDE_CASES]

# A few bytes: the ratio fields are priced at their widest varint and the
# fused header is charged per Linear rather than per blob.  A regression that
# prices the frame twice, or by a heuristic pad, blows through this.
SIDE_SLACK_BOUND = 64


def _encode_side(family, rung, shape):
    import torch
    from tessera.export import encode_linear_planes

    spec = get_tessera_family(family)
    wire = tessera_wire_recipe(spec, rung)
    generator = torch.Generator().manual_seed(1609)
    weight = torch.randn(shape, generator=generator, dtype=torch.float32)
    exported, unit, _forests = encode_linear_planes(
        weight, grid=spec.payload_grid(), q256=rung,
        name=spec.format_name(rung, recipe=wire), verify=False, scale_refit=1,
    )
    if family == "TESSERA_E4M3_K1" and rung == 1023:
        from tessera.container import parse
        from tessera.manifest import BodyKind, ScalePlaneKind
        from tessera.planes import PlaneKind

        parsed = parse(exported.blob)
        manifest = parsed.manifest
        assert manifest.body is BodyKind.WINDOW
        assert manifest.scale_plane.kind is ScalePlaneKind.CHANNEL
        assert (manifest.geometry.rows, manifest.geometry.columns) == shape
        assert manifest.rates == unit.rates
        assert set(manifest.rates) == {3, 4}
        assert sum(manifest.rates) * 256 == rung * shape[1]
        assert manifest.window_bits > max(manifest.rates)
        assert unit.window_codes.numel() == 2 ** manifest.window_bits
        assert unit.scale_rows.numel() == shape[0]
        planes = {plane.kind: plane for plane in manifest.planes}
        assert planes[PlaneKind.DIAG_SV].counts[-1] == shape[0]
        assert planes[PlaneKind.ALPHABET].counts[-1] == unit.window_codes.numel()
        assert planes[PlaneKind.BODY].counts[-1] > 0
        assert parsed.side_bytes > 24
        assert len(parsed.plane_region) == exported.exact_bytes
    return spec, exported


@pytest.mark.timeout(300)
@pytest.mark.parametrize("family,rung,shape", SIDE_CASES, ids=SIDE_IDS)
def test_the_price_covers_the_container_and_fused_wire_and_is_tight(family, rung, shape):
    """One genuine encode carries both byte-accounting regressions (#2011).

    Container coverage and fused tightness consume the same deterministic
    writer output. Keep both checks beside that output so each case pays for
    the producer once, including under xdist scheduling.
    """
    from tessera.fused import pack_fused

    spec, exported = _encode_side(family, rung, shape)
    price = tessera_tensor_payload_breakdown(
        shape, family=spec, body_rate_q256=rung
    )["total_bytes"]
    assert isinstance(price, int)
    assert price >= len(exported.blob), (
        f"priced {price} B, the container is {len(exported.blob)} B "
        f"(plane region {exported.exact_bytes} B)"
    )

    member = "down_proj"
    wire = pack_fused([(member, shape[0], exported.blob)])
    # Without a caller-supplied name the price carries the frame but not the
    # name; add the name back to compare with the wire.
    slack = price + len(member) - len(wire)
    assert 0 <= slack <= SIDE_SLACK_BOUND, (
        f"priced {price} B (+{len(member)} B name), wire is {len(wire)} B, "
        f"slack {slack} B"
    )


@pytest.mark.timeout(300)
@pytest.mark.parametrize("family,rung,shape", SIDE_CASES[:1], ids=SIDE_IDS[:1])
def test_the_member_name_is_priced_exactly_from_the_caller(family, rung, shape):
    spec = get_tessera_family(family)
    bare = tessera_tensor_payload_breakdown(shape, family=spec, body_rate_q256=rung)
    named = tessera_tensor_payload_breakdown(
        shape, family=spec, body_rate_q256=rung, member_name="down_proj"
    )
    assert isinstance(named["total_bytes"], int)
    assert isinstance(bare["total_bytes"], int)
    assert named["total_bytes"] - bare["total_bytes"] == len("down_proj")
    assert named["member_name_bytes"] == len("down_proj")


@pytest.mark.timeout(300)
def test_a_packed_expert_stack_pays_one_member_name_per_expert():
    from prismaquant.tessera_footprint import tessera_member_name_bytes

    assert tessera_member_name_bytes(
        "model.layers.3.mlp.experts.down_proj.weight", (256, 2048, 4096)
    ) == 256 * len("down_proj")
    assert tessera_member_name_bytes(
        "model.layers.3.mlp.shared_experts.gate_proj.weight", (2048, 4096)
    ) == len("gate_proj")


# ---------------------------------------------------------------------------
# Use the producer's payload-free API when the installed producer supplies it.

def test_modern_producer_pricing_never_materializes_payloads(monkeypatch):
    if not hasattr(tessera_layout, "build_plane_extents"):
        pytest.skip("installed Tessera predates the payload-free extent API")

    def forbid(*args, **kwargs):
        raise AssertionError("pricing allocated or hashed a placeholder payload")

    monkeypatch.setattr(tessera_footprint, "bytes", forbid, raising=False)
    monkeypatch.setattr(tessera_layout, "bytes", forbid, raising=False)
    monkeypatch.setattr(tessera_footprint, "build_planes", forbid)
    monkeypatch.setattr(tessera_footprint, "build_terminal", forbid)
    result = tessera_footprint.tessera_tensor_payload_breakdown(
        (2048, 4096), family="TESSERA_E4M3_K1", body_rate_q256=1024)
    assert result["payload_bytes"] > 0
    assert result["plane_elements"]


def test_older_producer_path_preserves_exact_report(monkeypatch):
    if not hasattr(tessera_layout, "build_plane_extents"):
        pytest.skip("comparison needs both producer pricing interfaces")
    kwargs = dict(family="TESSERA_E4M3_K1", body_rate_q256=1024)
    expected = tessera_footprint.tessera_tensor_payload_breakdown((2048, 4096), **kwargs)
    monkeypatch.setattr(tessera_footprint, "_build_plane_extents", None)
    monkeypatch.setattr(tessera_footprint, "_build_terminal_extent", None)
    assert tessera_footprint.tessera_tensor_payload_breakdown((2048, 4096), **kwargs) == expected


def test_footprint_refuses_an_anchor_table_with_too_few_codes():
    with pytest.raises(tessera_footprint.TesseraFormatError, match=(
        r"rate 4: alphabet has 2 anchors, \|A_R\| = 2\^\(R\+1\) = 32$"
    )):
        tessera_footprint.tessera_tensor_payload_breakdown(
            (32, 128), family="TESSERA_E4M3_K1", body_rate_q256=1024, alphabets={4: (0, 1)})
