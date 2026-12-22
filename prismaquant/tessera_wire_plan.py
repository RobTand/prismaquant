"""Tessera wire plans, serialisable families, and menu cache bounds."""
from __future__ import annotations

from functools import lru_cache

from tessera.scale_codec import GROUP_WEIGHTS, HALF_WEIGHTS
from tessera.manifest import RotationState

from .tessera_formats import (
    _HARDWARE_BASES, _MAX_ARITY_SEARCH, _STRUCTURES, TesseraFamily, TesseraFormatError,
    family_cache_bound, family_rate_cap, grid_space_rung_keys,
    _resolved_recipe, lazily_sized_cache, parse_tessera_format_name, pricing_family, tessera_family, tessera_served_wire_recipe,
)

#: Segment-2b scale geometry.  These are the values ``artifact_bpp`` already
#: prices (``SCALE_PLANE_BITS_Q256``); rendering on different ones would make
#: the surrogate and the accountant disagree about the same artifact.  Also
#: the encoder defaults at the pinned Tessera revision.
TESSERA_GROUP = GROUP_WEIGHTS
TESSERA_HALF = HALF_WEIGHTS

#: The DECORATION this producer's plan commits to -- the three encode
#: settings a wire recipe does not carry and a lane predicate reads
#: (``native_extensions[].lane.requires``: ``rotation``, ``diagonals``,
#: ``release_overrides``).  Stated ONCE here, read by both
#: :func:`~prismaquant.tessera_render._encode_planned_unit` (what the render encodes) and
#: :func:`planned_wire_facts` (what the lane gate is told the render will
#: encode), so the plan the gate admits is the plan the encoder writes.
#: Changing one of these changes which lanes read the bytes; the gate reads
#: the change on the same commit and nothing here has to be re-taught.
TESSERA_PLANNED_ROTATION = RotationState.NONE
TESSERA_PLANNED_DIAGONALS = False
#: A count, as the loader reads it (``release_index.numel()``): a plan with no
#: RELEASE plane carries zero overrides.
TESSERA_PLANNED_RELEASE_OVERRIDES = 0


@lazily_sized_cache(family_cache_bound)
def _grid_for(family: TesseraFamily):
    """The grid this family renders through -- **the family's own**.

    Deliberately not a second base->grid map.  This function held one until
    2026-09-02, listing ``E2M1`` and ``E4M3``, while ``tessera_formats`` held
    the map the pricing, the footprint and the menu read.  When ``BF16`` was
    admitted to that map the family became namable, priceable and enumerable
    and *silently unallocatable*: the copy here still called it a free base,
    so ``tessera_rung_is_serialisable`` answered False, so
    ``_producer_eligible`` answered False, so the menu dropped every rung of
    it in **both** modes.  Nothing raised, and the family looked finished
    from every side an accountant can see.  One map, read here.

    The refusal that remains is a fact about the grid rather than a fact
    about this module's knowledge: a free/Lloyd-Max base is measurable but
    not serialisable -- its values are fitted to the tensor and no identifier
    reproduces them, so it needs a VALUES plane first.  ``_HARDWARE_BASES``
    is the single statement of which bases are not that.

    Sized by ``tessera_formats.family_cache_bound``: keyed per family, asked
    per family.
    """
    if family.base not in _HARDWARE_BASES:
        raise NotImplementedError(
            f"{family.name}: only hardware base grids render today "
            f"({sorted(_HARDWARE_BASES)}). A free/Lloyd-Max base is measurable "
            "but not serialisable -- its values are fitted to the tensor and "
            "no identifier reproduces them, so it needs a VALUES plane first."
        )
    return family.payload_grid()


@lazily_sized_cache(family_cache_bound)
def family_grid_is_serialisable(family: TesseraFamily) -> bool:
    """Is this family's grid a permanent wire commitment?

    A property of the **grid**, so it is asked once per family and never once
    per rate.  It was asked per rung until 2026-09-02, behind an ``lru_cache``
    sized 64 against menus of thousands of names -- so the cache thrashed and
    every rung re-hashed the whole grid.  That cost nothing while the widest
    grid held 256 values and became the dominant cost of a menu the moment the
    16-bit family was admitted at 65536: one 2048x1024 unit's *attested* menu
    went from 0.19 s to 52 s, and a profile put 234 of 234.5 s in
    ``grid_digest`` -- computing 6916 times, at 34 ms each, an answer that
    cannot vary with the rate.  ``route_admission`` budgets 0.072 ms for this
    leg; asking the grid rather than the rung is what keeps that true.

    Sized by ``tessera_formats.family_cache_bound``: keyed per family, asked
    per family.  The ``maxsize=64`` that thrashed per rung is now this space,
    and moves with the roster instead of the key.
    """
    from tessera.alphabet import SERIALISABLE_GRIDS, grid_digest

    try:
        grid = _grid_for(family)
    except NotImplementedError:
        return False           # a free base: no identifier reproduces its values
    return grid_digest(grid) in SERIALISABLE_GRIDS


def clear_serialisable_cache() -> None:
    """Forget which grids are wire commitments.

    ``SERIALISABLE_GRIDS`` is a permanent registry, so memoising against it is
    safe in production and only a test ever moves it.  When one does, it has to
    clear **both** levels: the answer is cached per family as well as per rung
    since 2026-09-02, and a test that clears only the rung cache reads the
    family's stale verdict and passes for the wrong reason -- which is what
    ``test_a_rung_that_renders_can_still_be_unwritable`` did the moment the
    per-family memo landed under it.  One function, so that a third level, if
    it ever appears, is cleared by everyone who already calls this.
    """

    tessera_rung_is_serialisable.cache_clear()
    family_grid_is_serialisable.cache_clear()


@lazily_sized_cache(grid_space_rung_keys)
def tessera_rung_is_serialisable(name: str, structure: str | None = None) -> bool:
    """Can the *wire* carry this rung's bytes at all?

    Distinct from "does a runtime serve it".  ``_grid_for`` admits any
    *hardware* base, while the reader resolves a grid by digest against
    ``SERIALISABLE_GRIDS``, which is a permanent wire commitment.  A rung that
    renders and is not committed dies in ``alphabet_plane()`` at export time --
    after the allocation and the whole production cache have been built -- so
    the menu must be able to ask up front rather than discover it in a
    traceback.

    Sized by :func:`~prismaquant.tessera_formats.grid_space_rung_keys`, the
    space this memo's key ranges over: the argument is a full format name, and
    ``parse_tessera_format_name`` admits a name from any family
    ``enumerate_grid_space`` can build, which is the same set the sentence
    above states -- 14,988 rung keys over twelve families, not the 6,916 of the
    four the menu admits.  It held ``maxsize=4096`` until 2026-09-03 and
    measured **0 hits against 6,916 misses on every pass** over one shape's
    research menu: the memo was smaller than the pass, so it evicted its own
    early entries before the pass reached the end and the next pass repeated
    all of it (RobTand/prismaquant#134, RobTand/tessera#46).  The reuse it
    exists for is per *unit* rather than per pass -- the answer is
    shape-independent, and a 122B MoE asks the same 6,916 names of it once per
    Linear -- so a memo that cannot survive one pass returns none of it.

    ``E4M3`` used to be that gap and no longer is: it was writable all along
    and merely missing from the registry, which tessera `a4de134` fixed after
    checking that its values are reader-reconstructible from the byte pattern
    exactly as E2M1's are.  The two sets coincide today, and this predicate
    still has to exist: it is what keeps them from silently diverging when a
    fourth grid renders.
    """
    parsed = parse_tessera_format_name(name, structure=structure)
    if parsed is None:
        return False
    return family_grid_is_serialisable(parsed[0])


def _render_wire_recipe(
        family, rung, *, recipe=None, structure=None, refuse_unattested=True, scale_group_k=None):
    """One recipe for a render, its plan-time facts and its shape price.

    Explicit recipes describe existing or experimental bytes and remain
    authoritative. Otherwise the existing producer resolver owns the served
    wire and its refusal; an absent structure retains its research default.
    Only a descriptive spec query resolves an unattested wire without raising,
    so it can report producer_eligible=False. Planning and rendering retain
    the strict default.
    """
    if structure is not None:
        if not isinstance(structure, str) or structure not in _STRUCTURES:
            raise ValueError(f"structure {structure!r} is not one of {sorted(_STRUCTURES)}")
    if recipe is not None:
        return _resolved_recipe(family, recipe, None, None, rung, scale_group_k)
    return tessera_served_wire_recipe(family, rung, structure=structure,
                                      refuse_unattested=refuse_unattested, scale_group_k=scale_group_k)


def planned_wire_facts(family, rung: int, *, recipe=None, structure=None) -> dict:
    """The wire this producer WILL encode for ``family`` at ``rung``, as lane facts.

    The byte-side vocabulary of ``tessera.serving.scheme.wire_facts_of_parsed``
    -- ``rates``, ``window_bits``, ``body``, ``plane``, ``release_overrides``,
    ``diagonals``, ``rotation``, ``start_state``, ``grid_arity`` -- read at
    PLAN time, before any tensor exists, from the same three sources the
    render encodes from: the family's grid, the wire recipe
    (``tessera_served_wire_recipe``, the producer's structure-aware resolver)
    and the decoration
    constants above.  ``lane_eligibility.cell_lane_admits`` hands this dict
    to ``tessera.metadata.decide_lane_requirements``, so a lane's
    published predicate is decided over what this producer plans rather than
    over the attested stamp the contract's cells were derived from; the test
    that pins this function against ``wire_facts_of_parsed`` on a real
    encode is what keeps "planned" and "encoded" one set of facts.

    The rate axis is the plan-time fact the kernel's column-width table
    cares about and the column count is not (``tessera.grammar.rate_set``):
    a root that is not an integer schedules the two rates bracketing it at
    every width, so the SET is known before the shape is.  ``start_state`` is
    ``False`` unconditionally: a plain ``EncodedUnit`` carries none, and this
    producer never writes the sliced-shard form that does.

    ``structure`` (``dense`` | ``routed_moe``) is the decision unit's own
    structure, handed in by the caller from the serving profile / decision
    unit and NEVER inferred from bytes or shapes.  When given it is stated as
    the ``structure`` fact, which Tessera's structure-scoped requirements
    (``column_rates_routed_moe``, v45) read.  When absent the key is omitted,
    so the decision core refuses such a requirement by name: absent evidence
    is not a pass.
    """
    from tessera.grammar import rate_set
    from tessera.manifest import BodyKind, ScalePlaneKind

    spec, k = pricing_family(family, rung, None)
    wire = _render_wire_recipe(spec, rung, recipe=recipe, structure=structure, scale_group_k=k)
    root = spec.root_rate(int(rung), recipe=wire)
    facts = {
        "rates": rate_set(root, cap=family_rate_cap(spec, wire)),
        "window_bits": int(wire.window_bits),
        "body": BodyKind(wire.body).name,
        "plane": ScalePlaneKind(wire.scale_plane).name,
        "release_overrides": TESSERA_PLANNED_RELEASE_OVERRIDES,
        "diagonals": TESSERA_PLANNED_DIAGONALS,
        "rotation": TESSERA_PLANNED_ROTATION.name,
        "start_state": False,
        "grid_arity": int(spec.arity),
    }
    if structure is not None:
        if structure not in _STRUCTURES:
            raise ValueError(
                f"planned_wire_facts: structure {structure!r} is not one of "
                f"{sorted(_STRUCTURES)}; the unit's structure is stated by its "
                "serving profile, never guessed")
        facts["structure"] = structure
    return facts


class TesseraMenuError(ValueError):
    """A Tessera menu request is malformed."""


@lru_cache(maxsize=1)
def menu_families() -> tuple[TesseraFamily, ...]:
    """The families a production menu enumerates, asked rather than listed.

    ``tessera_family`` refuses a family whose **body** the encoder cannot
    afford, so the refusal is the filter.  The wall is the TCQ body's, not the
    grid's: a coset step scores ``2^payload_bits`` anchors, so E4M3 at arity 2
    is refused at 65536 of them -- while BF16, whose grid is twice as wide
    again, is admitted, because every rung of it is the WINDOW body, which
    scores ``2^window_bits`` states and has no forest at all.  A family whose
    grid is not in Tessera's ``SERIALISABLE_GRIDS`` is dropped for the same
    reason ``tessera_rung_is_serialisable`` exists: it renders and cannot be
    written.
    """
    out: list[TesseraFamily] = []
    for base in sorted(_HARDWARE_BASES):
        for arity in range(1, _MAX_ARITY_SEARCH + 1):
            try:
                spec = tessera_family(base, arity)
            except TesseraFormatError:
                continue  # the encoder refuses this family's cost
            try:
                writable = family_grid_is_serialisable(spec)
            except Exception:
                continue
            if writable:
                out.append(spec)
    out.sort(key=lambda f: (f.base, f.arity))
    return tuple(out)


# ---------------------------------------------------------------------------
# The menu cache bound
# ---------------------------------------------------------------------------
#
# Two memos price one rung on one shape: ``tessera_menu._shard_geometry`` and
# ``tessera_footprint._exact_bits_for_shape``.  Both are keyed by
# ``(family, rung, rows, cols)``, so their size is a product of two factors,
# and both factors are named rather than picked -- see
# :func:`menu_rungs_per_shape` and :func:`menu_cache_shapes`.  The bound they
# multiply out to used to be the literal 4096, which was comfortably more than
# a menu at three families and *less than one shape's menu* at four: a single
# pass over one shape then evicted its own entries and the next pass recomputed
# every one of them (tessera#46).

MENU_CACHE_SHAPES_ENV = "PRISMAQUANT_TESSERA_MENU_CACHE_SHAPES"

#: Distinct 2-D Linear shapes in GLM-5.3-Flash, the largest model this menu is
#: asked about -- **counted, not assumed**.  Reading the safetensors headers of
#: ``/mnt/shared/models/GLM-5.3-Flash-BF16`` (120 shards) finds 37,861 two-
#: dimensional ``*.weight`` tensors outside the embedding and exactly 25
#: distinct ``(rows, cols)`` among them, the widest being ``(154880, 4096)``
#: and the most common ``(2048, 4096)`` at 24,854 tensors.  That ratio is the
#: whole reason these memos exist: a pass walks *units*, and units repeat
#: shapes roughly 1500:1, so a cache that holds every distinct shape of a model
#: of this class prices each one once.  Recount it on another model with::
#:
#:     for each shard: read the safetensors header, count distinct
#:     tuple(v["shape"]) over 2-D "*.weight" entries
DEFAULT_MENU_CACHE_SHAPES = 25


def menu_rungs_per_shape() -> int:
    """The widest menu one shape can produce.  Computed, never guessed.

    :func:`expand_tessera_menu` walks every ``q256`` in each family's
    ``mathematical_q256_bounds`` at ``step_q256=1`` and prices each one at the
    shape it was handed, so this sum *is* the number of entries one pass over
    one shape fills -- 6916 today, against 3055 before the 16-bit family was
    admitted.  It is the floor under :func:`menu_cache_bound`: a memo smaller
    than this evicts a shape's own entries while that shape is still being
    priced, which is exactly the failure tessera#46 reports.

    Asked of :func:`menu_families` rather than listed, so admitting a family
    moves this number and the bound with it.  Deliberately **not** memoised on
    its own: it is a sum over four specs, and a second memo over a memo that a
    test can clear (``menu_families.cache_clear``) is a staleness class bought
    for nothing.
    """
    total = 0
    for spec in menu_families():
        lo, hi = spec.mathematical_q256_bounds
        total += int(hi) - int(lo) + 1
    return total


def menu_cache_shapes() -> int:
    """How many distinct Linear shapes one pass keeps live.  Configured.

    This is the memory decision, and it is the only one here: every other term
    in the bound is computed.  The default is
    :data:`DEFAULT_MENU_CACHE_SHAPES` -- a count taken off a real 122B MoE, not
    a round number -- and ``PRISMAQUANT_TESSERA_MENU_CACHE_SHAPES`` moves it for
    a model with a wider shape roster or a box with less memory to spend.  What
    it may **not** do is drop below one shape.  One shape is not a taste, it is
    the requirement -- a memo that cannot hold the menu it is being asked to
    build evicts its own entries, which is tessera#46 -- so a setting under it
    is refused rather than clamped, and the refusal names the reason.
    """
    import os

    raw = os.environ.get(MENU_CACHE_SHAPES_ENV, "")
    if not raw.strip():
        return DEFAULT_MENU_CACHE_SHAPES
    try:
        shapes = int(raw)
    except ValueError:
        raise TesseraMenuError(
            f"{MENU_CACHE_SHAPES_ENV}={raw!r} is not an integer number of shapes"
        ) from None
    if shapes < 1:
        raise TesseraMenuError(
            f"{MENU_CACHE_SHAPES_ENV}={raw!r}: a menu memo holds whole shapes, "
            f"so it must retain at least one"
        )
    return shapes


#: Shapes the **geometry** memo retains -- one, and the reason is its entry,
#: not its taste.  ``_ShardGeometry.rates`` is Tessera's whole Bresenham column
#: schedule, one integer per column, so an entry costs O(cols) rather than the
#: flat ~350 B a byte total costs: ``tracemalloc`` over a saturating pass
#: measures **8,735 B an entry at 1024 columns and 131,615 B at 16,384**, i.e.
#: 58 MiB and 868 MiB for a single shape's 6916 rungs.  Retaining 25 shapes
#: there would commit 1.4 GiB on GLM's narrowest expert and 21 GiB on its
#: widest -- a memory decision nobody would make deliberately, so it is
#: declined deliberately instead.  One shape is the whole requirement anyway:
#: it is exactly what makes a shape unable to evict itself, and this memo fills
#: on the TP>1 path alone (at tp=1 ``tessera_shape_legal`` answers without it,
#: measured: 0 fills in a 6764-rung research pass).
GEOMETRY_CACHE_SHAPES = 1


def menu_cache_bound(shapes: "int | None" = None) -> int:
    """Entries a per-(rung, shape) menu memo may hold.

    ``menu_rungs_per_shape() * shapes`` -- the widest menu one shape can
    produce, times the number of shapes that memo keeps live.  The first factor
    is computed and the second is stated; neither is a round number chosen to
    be safe, and the product is 172,900 today against the 4096 that could not
    hold one shape.

    ``shapes`` defaults to :func:`menu_cache_shapes`.  It is a parameter
    because the two memos this sizes do **not** cost the same per entry, and
    averaging them would hide a factor of 25 to 375 depending on the column
    count: see :data:`GEOMETRY_CACHE_SHAPES`.

    The memory the default commits is measured, not estimated.  ``tracemalloc``
    around a saturating pass, differenced against the same pass with the memo
    cleared, puts ``_exact_bits_for_shape`` at **351 B an entry** -- and at 351
    B at every shape measured, ``(256,256)``, ``(2048,1024)`` and
    ``(4096,16384)``, because the entry is a ``Fraction`` and a tuple key and
    neither grows with the tensor.  So one retained shape is **2.32 MiB** and
    the default 25 shapes is **57.9 MiB**, for the whole distinct-shape roster
    of a 122B MoE.  ``_shard_geometry`` is the other case and is sized apart.
    """
    per_shape = menu_cache_shapes() if shapes is None else int(shapes)
    return menu_rungs_per_shape() * per_shape


def menu_scaled_cache(fn=None, *, shapes: "int | None" = None):
    """Memoise a per-(rung, shape) function at :func:`menu_cache_bound`.

    ``lru_cache`` fixes its size when the decorator runs, and this bound cannot
    be known then: it asks :func:`menu_families`, which builds every family and
    asks Tessera which grids serialise.  So the memo is built on the first call
    and the wrapper forwards ``cache_info`` / ``cache_clear`` -- which is what
    lets a test read the bound off the live memo instead of restating it.

    ``shapes`` overrides the shape retention for one memo whose entries are not
    the flat ones the default was measured on.

    The mechanism itself lives in ``tessera_formats.lazily_sized_cache``, which
    is the leaf module and where the *other* two lazily sized memos are
    (prismaquant#134): this function supplies the *bound* derived from
    :func:`menu_families`.  Two spellings of one wrapper is how two memos drift apart.
    """
    def decorate(target):
        return lazily_sized_cache(lambda: menu_cache_bound(shapes))(target)

    return decorate if fn is None else decorate(fn)
